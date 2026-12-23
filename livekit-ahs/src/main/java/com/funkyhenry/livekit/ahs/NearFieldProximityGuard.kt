/*
 * Copyright 2026 LiveKit, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.funkyhenry.livekit.ahs

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Passive near-field acoustic coupling detector & cross-device capture echo gate over LiveKit DataChannel.
 *
 * Both near-field devices keep playing remote audio normally (1st pass always audible). Once
 * same-room coupling is detected via lightweight 5-byte/40ms envelope packets, the near-field
 * peer's real-time speaker level (`peerRen`) is used as a far-end echo reference to duck
 * local microphone capture by -24 dB whenever the local mic is only picking up the peer's speaker
 * echo (`localCap < peerRenHold - 4 dB`), breaking 2nd/3rd/4th echo loops while preserving
 * continuous double-talk speech.
 */
class NearFieldProximityGuard(
    private val localIdentity: String,
    private val onStateChanged: (peerId: String, nearField: Boolean, score: Double, reason: String) -> Unit,
    private val onSendSync: (packet: ByteArray) -> Unit,
    private val nowMsProvider: () -> Long = System::currentTimeMillis,
) {
    private val lock = Any()
    private val localCap = FloatArray(WINDOW_SAMPLES) { SILENCE_DB }
    private val localRen = FloatArray(WINDOW_SAMPLES) { SILENCE_DB }
    private var localWriteIdx = 0
    private var localCount = 0

    // 10 ms -> 20 ms downsampling accumulators
    private var capAccum = 0.0
    private var capFrames = 0
    private var renAccum = 0.0
    private var renFrames = 0
    private var latestRen20ms = SILENCE_DB

    // Outgoing 2-sample (40 ms) batch -> 5 bytes per packet (125 B/s)
    private val outCap = ByteArray(BATCH_SAMPLES)
    private val outRen = ByteArray(BATCH_SAMPLES)
    private var outIdx = 0
    private var evalTick = 0

    private val peers = LinkedHashMap<String, PeerState>()

    @Volatile
    var lastDuckDb: Double = 0.0
        private set

    @Volatile
    var enabled: Boolean = true
        set(value) {
            field = value
            if (!value) {
                lastDuckDb = 0.0
                val toClear = mutableListOf<String>()
                synchronized(lock) {
                    for ((id, state) in peers) {
                        if (state.nearField) {
                            state.nearField = false
                            state.hitStreak = 0
                            state.uncorrelatedActiveTicks = 0
                            toClear.add(id)
                        }
                    }
                }
                for (id in toClear) {
                    onStateChanged(id, false, 0.0, "disabled")
                }
            }
        }

    private class PeerState {
        val cap = FloatArray(WINDOW_SAMPLES) { SILENCE_DB }
        val ren = FloatArray(WINDOW_SAMPLES) { SILENCE_DB }
        var writeIdx = 0
        var count = 0
        var nearField = false
        var hitStreak = 0
        var uncorrelatedActiveTicks = 0
        var lastScore = 0.0
        var lastReason = ""
        var recentRenHoldDb = SILENCE_DB.toDouble()
        var recentRenHoldAtMs = 0L
    }

    /**
     * Feed a 10 ms audio frame's input RMS level (dBFS).
     * Returns a 5-byte binary envelope packet every 40 ms on capture frames, or null otherwise.
     */
    fun onAudioFrame(direction: String, inputDbfs: Double): ByteArray? {
        val clamped = inputDbfs.coerceIn(SILENCE_DB.toDouble(), 0.0)
        synchronized(lock) {
            if (direction == "render") {
                renAccum += clamped
                renFrames++
                if (renFrames >= 2) {
                    latestRen20ms = (renAccum / renFrames).toFloat()
                    renAccum = 0.0
                    renFrames = 0
                }
                return null
            }
            if (direction != "capture") return null

            capAccum += clamped
            capFrames++
            if (capFrames < 2) return null

            val cap20ms = (capAccum / capFrames).toFloat()
            val ren20ms = latestRen20ms
            capAccum = 0.0
            capFrames = 0

            localCap[localWriteIdx] = cap20ms
            localRen[localWriteIdx] = ren20ms
            localWriteIdx = (localWriteIdx + 1) % WINDOW_SAMPLES
            if (localCount < WINDOW_SAMPLES) localCount++

            outCap[outIdx] = quantizeDb(cap20ms)
            outRen[outIdx] = quantizeDb(ren20ms)
            outIdx++
            if (outIdx < BATCH_SAMPLES) return null
            outIdx = 0

            val pkt = ByteArray(1 + 2 * BATCH_SAMPLES)
            pkt[0] = TYPE_ENVELOPE
            outCap.copyInto(pkt, 1)
            outRen.copyInto(pkt, 1 + BATCH_SAMPLES)
            return pkt
        }
    }

    /**
     * Compute target capture ducking gain (0.0 dB or -24.0 dB) for the current 10 ms capture frame
     * based on active near-field peers' real-time speaker output.
     */
    fun targetCaptureDuckDb(localCapDbfs: Double): Double {
        if (!enabled) {
            lastDuckDb = 0.0
            return 0.0
        }
        val now = nowMsProvider()
        var maxNearFieldPeerRen = SILENCE_DB.toDouble()
        synchronized(lock) {
            for (peer in peers.values) {
                if (!peer.nearField) continue
                val ageMs = (now - peer.recentRenHoldAtMs).coerceAtLeast(0L)
                val effectiveRen = if (ageMs <= REN_HOLD_MS) {
                    peer.recentRenHoldDb
                } else {
                    val decayDb = ((ageMs - REN_HOLD_MS) / 20.0) * 3.0
                    (peer.recentRenHoldDb - decayDb).coerceAtLeast(SILENCE_DB.toDouble())
                }
                if (effectiveRen > maxNearFieldPeerRen) {
                    maxNearFieldPeerRen = effectiveRen
                }
            }
        }
        val duckDb = if (maxNearFieldPeerRen >= PEER_REN_ACTIVE_DB &&
            localCapDbfs < maxNearFieldPeerRen - DOUBLE_TALK_MARGIN_DB
        ) {
            ECHO_DUCK_DB
        } else {
            0.0
        }
        lastDuckDb = duckDb
        return duckDb
    }

    /** Handle an incoming DataChannel packet from [senderId]. */
    fun onPacketReceived(senderId: String, packet: ByteArray) {
        if (senderId.isBlank() || senderId == localIdentity || packet.isEmpty()) return
        when (packet[0]) {
            TYPE_ENVELOPE -> handleEnvelope(senderId, packet)
            TYPE_SYNC -> handleSync(senderId, packet)
        }
    }

    fun isPeerNearField(peerId: String): Boolean = synchronized(lock) { peers[peerId]?.nearField == true }

    fun nearFieldSummary(): String = synchronized(lock) {
        if (!enabled) return "近场回声门控：已关闭"
        val active = peers.entries.filter { it.value.nearField }
        if (active.isEmpty()) {
            val best = peers.entries.maxByOrNull { it.value.lastScore }
            return if (best != null) {
                "近场回声门控：监测中（${best.key} r=${"%.2f".format(best.value.lastScore)}）"
            } else {
                "近场回声门控：监测中（等待对端包络）"
            }
        }
        val desc = active.joinToString(", ") { "${it.key}(r=${"%.2f".format(it.value.lastScore)} ${it.value.lastReason})" }
        val gateTag = if (lastDuckDb < -1.0) " | 正在压低回声 ${"%.0f".format(lastDuckDb)} dB" else " | 正常放行"
        "近场回声门控：同组 $desc$gateTag"
    }

    fun removePeer(peerId: String) {
        val wasNearField = synchronized(lock) { peers.remove(peerId)?.nearField == true }
        if (wasNearField) {
            onStateChanged(peerId, false, 0.0, "peer_left")
        }
    }

    private fun handleEnvelope(senderId: String, packet: ByteArray) {
        if (packet.size < 1 + 2 * BATCH_SAMPLES) return
        var notifyChange: Triple<Boolean, Double, String>? = null
        var syncPkt: ByteArray? = null
        val now = nowMsProvider()

        synchronized(lock) {
            val peer = peers.getOrPut(senderId) { PeerState() }
            var batchRenMax = SILENCE_DB.toDouble()
            for (i in 0 until BATCH_SAMPLES) {
                val cVal = packet[1 + i].toFloat()
                val rVal = packet[1 + BATCH_SAMPLES + i].toFloat()
                peer.cap[peer.writeIdx] = cVal
                peer.ren[peer.writeIdx] = rVal
                peer.writeIdx = (peer.writeIdx + 1) % WINDOW_SAMPLES
                if (peer.count < WINDOW_SAMPLES) peer.count++
                if (rVal > batchRenMax) batchRenMax = rVal.toDouble()
            }
            val holdAge = (now - peer.recentRenHoldAtMs).coerceAtLeast(0L)
            if (batchRenMax >= peer.recentRenHoldDb || holdAge > REN_HOLD_MS) {
                peer.recentRenHoldDb = batchRenMax
                peer.recentRenHoldAtMs = now
            }

            if (!enabled) return
            evalTick++
            if (evalTick % EVAL_EVERY_PACKETS != 0) return // evaluate every 200 ms
            if (localCount < MIN_EVAL_SAMPLES || peer.count < MIN_EVAL_SAMPLES) return

            val len = minOf(localCount, peer.count)
            val lCap = linearize(localCap, localWriteIdx, len)
            val lRen = linearize(localRen, localWriteIdx, len)
            val pCap = linearize(peer.cap, peer.writeIdx, len)
            val pRen = linearize(peer.ren, peer.writeIdx, len)

            val lCapMax = maxOfArray(lCap)
            val lRenMax = maxOfArray(lRen)
            val pCapMax = maxOfArray(pCap)
            val pRenMax = maxOfArray(pRen)
            val lCapStd = stdOfArray(lCap)
            val pCapStd = stdOfArray(pCap)
            val pRenStd = stdOfArray(pRen)

            var bestR = 0.0
            var hit = false
            var reason = ""

            // Path 1: Direct air coupling (simultaneous room capture, |lag| <= 100 ms)
            if (lCapStd >= MIN_STD_DB && pCapStd >= MIN_STD_DB && lCapMax >= -48f && pCapMax >= -48f) {
                val (rDirect, lagDirect) = maxCrossCorr(lCap, pCap, -DIRECT_MAX_LAG, DIRECT_MAX_LAG)
                if (rDirect > bestR) bestR = rDirect
                val notRemoteLeak = abs(lagDirect) <= 3 || lCapMax > lRenMax + 2f || pCapMax > pRenMax + 2f
                if (rDirect >= CORR_THRESHOLD && notRemoteLeak) {
                    hit = true
                    reason = "direct@${lagDirect * 20}ms"
                }
            }

            // Path 2: Cross-device speaker-to-mic echo return (peerRen leads localCap by 0..200 ms while localRen is quiet)
            if (!hit && pRenStd >= MIN_STD_DB && lCapStd >= MIN_STD_DB && pRenMax >= -45f && lCapMax >= -52f) {
                val localSpeakerQuiet = lRenMax < -48f || lCapMax > lRenMax + 6f
                if (localSpeakerQuiet) {
                    val (rEcho, lagEcho) = maxCrossCorr(pRen, lCap, 0, ECHO_MAX_LAG)
                    if (rEcho > bestR) bestR = rEcho
                    if (rEcho >= CORR_THRESHOLD) {
                        hit = true
                        reason = "echo@${lagEcho * 20}ms"
                    }
                }
            }

            peer.lastScore = bestR
            if (hit) {
                peer.hitStreak++
                peer.uncorrelatedActiveTicks = 0
                peer.lastReason = reason
                if (!peer.nearField && peer.hitStreak >= CONFIRM_HITS) {
                    peer.nearField = true
                    notifyChange = Triple(true, bestR, reason)
                    syncPkt = buildSyncPacket(senderId, true, bestR)
                }
            } else {
                peer.hitStreak = 0
                if (peer.nearField) {
                    val peerActivelySpeaking = pCapStd >= 4.0 && pCapMax >= -42f
                    val localSpeakerQuiet = lRenMax < -48f
                    if (peerActivelySpeaking && localSpeakerQuiet && bestR < RELEASE_CORR_THRESHOLD) {
                        peer.uncorrelatedActiveTicks++
                        if (peer.uncorrelatedActiveTicks >= RELEASE_TICKS) {
                            peer.nearField = false
                            peer.uncorrelatedActiveTicks = 0
                            peer.lastReason = "left_room"
                            notifyChange = Triple(false, bestR, "left_room")
                            syncPkt = buildSyncPacket(senderId, false, bestR)
                        }
                    } else if (bestR >= 0.45) {
                        peer.uncorrelatedActiveTicks = 0
                    }
                }
            }
        }

        notifyChange?.let { (active, score, reason) ->
            onStateChanged(senderId, active, score, reason)
        }
        syncPkt?.let(onSendSync)
    }

    private fun handleSync(senderId: String, packet: ByteArray) {
        if (packet.size < 4 || !enabled) return
        val active = packet[1].toInt() != 0
        val score = (packet[2].toInt() and 0xFF) / 100.0
        val target = packet.copyOfRange(3, packet.size).toString(Charsets.UTF_8)
        if (target != localIdentity) return

        val changed = synchronized(lock) {
            val peer = peers.getOrPut(senderId) { PeerState() }
            if (peer.nearField == active) {
                false
            } else {
                peer.nearField = active
                peer.hitStreak = if (active) CONFIRM_HITS else 0
                peer.uncorrelatedActiveTicks = 0
                peer.lastScore = max(peer.lastScore, score)
                peer.lastReason = if (active) "peer_sync" else "peer_release"
                true
            }
        }
        if (changed) {
            onStateChanged(senderId, active, score, if (active) "peer_sync" else "peer_release")
        }
    }

    companion object {
        const val TOPIC = "ahs-nf"
        private const val TYPE_ENVELOPE: Byte = 1
        private const val TYPE_SYNC: Byte = 2
        private const val BATCH_SAMPLES = 2 // 2 * 20 ms = 40 ms (5 bytes/packet)
        private const val EVAL_EVERY_PACKETS = 5 // 5 * 40 ms = 200 ms
        private const val WINDOW_SAMPLES = 80 // 80 * 20 ms = 1.6 s
        private const val MIN_EVAL_SAMPLES = 40 // 0.8 s
        private const val SILENCE_DB = -90f
        private const val MIN_STD_DB = 3.5
        private const val CORR_THRESHOLD = 0.72
        private const val RELEASE_CORR_THRESHOLD = 0.35
        private const val DIRECT_MAX_LAG = 5 // 卤100 ms
        private const val ECHO_MAX_LAG = 10 // 0..+200 ms
        private const val CONFIRM_HITS = 2 // ~0.4 s
        private const val RELEASE_TICKS = 25 // ~5 s of active uncorrelated speech
        private const val REN_HOLD_MS = 380L // covers 40 ms packet + jitter + inter-word room tail
        private const val PEER_REN_ACTIVE_DB = -48.0
        private const val DOUBLE_TALK_MARGIN_DB = 4.0
        private const val ECHO_DUCK_DB = -24.0

        internal fun quantizeDb(db: Float): Byte = db.toInt().coerceIn(-100, 0).toByte()

        internal fun buildSyncPacket(targetIdentity: String, active: Boolean, score: Double): ByteArray {
            val idBytes = targetIdentity.toByteArray(Charsets.UTF_8)
            val pkt = ByteArray(3 + idBytes.size)
            pkt[0] = TYPE_SYNC
            pkt[1] = if (active) 1 else 0
            pkt[2] = (score * 100.0).toInt().coerceIn(0, 100).toByte()
            idBytes.copyInto(pkt, 3)
            return pkt
        }

        private fun linearize(ring: FloatArray, writeIdx: Int, len: Int): FloatArray {
            val out = FloatArray(len)
            var idx = (writeIdx - len + WINDOW_SAMPLES) % WINDOW_SAMPLES
            for (i in 0 until len) {
                out[i] = ring[idx]
                idx = (idx + 1) % WINDOW_SAMPLES
            }
            return out
        }

        private fun maxOfArray(a: FloatArray): Float {
            var m = Float.NEGATIVE_INFINITY
            for (v in a) if (v > m) m = v
            return m
        }

        private fun stdOfArray(a: FloatArray): Double {
            if (a.isEmpty()) return 0.0
            var sum = 0.0
            for (v in a) sum += v
            val mean = sum / a.size
            var sq = 0.0
            for (v in a) {
                val d = v - mean
                sq += d * d
            }
            return sqrt(sq / a.size)
        }

        /**
         * Normalized Pearson cross-correlation of [lead] vs [follow] where positive lag means
         * `lead[i]` aligns with `follow[i + lag]`.
         */
        internal fun maxCrossCorr(lead: FloatArray, follow: FloatArray, minLag: Int, maxLag: Int): Pair<Double, Int> {
            val n = minOf(lead.size, follow.size)
            var bestR = -1.0
            var bestLag = 0
            for (lag in minLag..maxLag) {
                val startA = max(0, -lag)
                val startB = max(0, lag)
                val count = n - abs(lag)
                if (count < 20) continue
                var sumA = 0.0
                var sumB = 0.0
                for (i in 0 until count) {
                    sumA += lead[startA + i]
                    sumB += follow[startB + i]
                }
                val meanA = sumA / count
                val meanB = sumB / count
                var dot = 0.0
                var normA = 0.0
                var normB = 0.0
                for (i in 0 until count) {
                    val da = lead[startA + i] - meanA
                    val db = follow[startB + i] - meanB
                    dot += da * db
                    normA += da * da
                    normB += db * db
                }
                val denom = sqrt(normA * normB)
                val r = if (denom > 1e-6) dot / denom else 0.0
                if (r > bestR) {
                    bestR = r
                    bestLag = lag
                }
            }
            return bestR to bestLag
        }
    }
}
