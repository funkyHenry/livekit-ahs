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

import android.content.Context
import io.livekit.android.AudioOptions
import io.livekit.android.audio.AudioProcessorOptions
import io.livekit.android.events.RoomEvent
import io.livekit.android.events.collect
import io.livekit.android.room.Room
import io.livekit.android.room.track.DataPublishReliability
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

/**
 * High-level facade for integrating LiveKit Near-Field AHS & Cross-Device Echo Gate (v2.2.2)
 * into any Android LiveKit application.
 *
 * Typical usage:
 * ```kotlin
 * val ahs = AhsEngine.create(context)
 * val room = LiveKit.create(
 *     context,
 *     overrides = LiveKitOverrides(audioOptions = ahs.audioOptions()),
 * )
 * ahs.attach(room, lifecycleScope)
 * // ... connect & publish mic with LocalAudioTrackOptions(autoGainControl = false)
 * // On disconnect:
 * ahs.release()
 * ```
 */
class AhsEngine private constructor(
    val config: AhsConfig,
    modelBytes: ByteArray?,
    private val onNearFieldEvent: ((NearFieldPeerEvent) -> Unit)? = null,
    private val onFrameMetrics: ((AhsFrameMetrics) -> Unit)? = null,
) : AutoCloseable {

    @Volatile
    private var attachedRoom: Room? = null

    @Volatile
    private var attachedScope: CoroutineScope? = null

    private var roomEventsJob: Job? = null

    @Volatile
    private var proximityGuard: NearFieldProximityGuard? = null

    val captureProcessor: LiveKitAhsAudioProcessor
    val renderProcessor: LiveKitAhsAudioProcessor

    init {
        val frameRelay: (AhsFrameMetrics) -> Unit = { metrics ->
            onFrameMetrics?.invoke(metrics)
            val guard = proximityGuard
            val room = attachedRoom
            val scope = attachedScope
            if (guard != null && room != null && scope != null) {
                val pkt = guard.onAudioFrame(metrics.direction, metrics.inputDbfs)
                if (pkt != null) {
                    scope.launch(Dispatchers.IO) {
                        runCatching {
                            room.localParticipant.publishData(
                                pkt,
                                DataPublishReliability.LOSSY,
                                NearFieldProximityGuard.TOPIC,
                            )
                        }
                    }
                }
            }
        }

        captureProcessor = LiveKitAhsAudioProcessor(
            direction = "capture",
            enabled = config.enableCaptureAhs,
            renderGuard = false,
            frequencyShiftHz = config.frequencyShiftHz,
            neuralModelBytes = modelBytes,
            useNeuralAhs = config.enableNeuralAhs && modelBytes != null,
            captureDuckDbProvider = { inputDbfs ->
                proximityGuard?.targetCaptureDuckDb(inputDbfs) ?: 0.0
            },
            onFrameMetrics = frameRelay,
        )

        renderProcessor = LiveKitAhsAudioProcessor(
            direction = "render",
            enabled = config.enableRenderGuard,
            renderGuard = true,
            frequencyShiftHz = 0.0,
            neuralModelBytes = null,
            useNeuralAhs = false,
            onFrameMetrics = frameRelay,
        )
    }

    /** Convenience helper to pass directly into `LiveKitOverrides(audioOptions = ahs.audioOptions())`. */
    fun audioOptions(): AudioOptions = AudioOptions(
        audioProcessorOptions = AudioProcessorOptions(
            capturePostProcessor = captureProcessor,
            renderPreProcessor = renderProcessor,
        ),
    )

    /**
     * Attach to a LiveKit [Room] so [NearFieldProximityGuard] exchanges 40 ms envelope packets
     * over DataChannel and gates cross-device echo loops automatically.
     *
     * Call before or immediately after `room.connect(...)`.
     */
    fun attach(room: Room, scope: CoroutineScope, localIdentity: String? = null) {
        detach()
        attachedRoom = room
        attachedScope = scope

        val resolvedId = localIdentity
            ?.takeIf { it.isNotBlank() }
            ?: room.localParticipant.identity?.value
            ?: "local"

        val guard = NearFieldProximityGuard(
            localIdentity = resolvedId,
            onStateChanged = { peerId, nearField, score, reason ->
                onNearFieldEvent?.invoke(NearFieldPeerEvent(peerId, nearField, score, reason))
            },
            onSendSync = { pkt ->
                scope.launch(Dispatchers.IO) {
                    runCatching {
                        room.localParticipant.publishData(
                            pkt,
                            DataPublishReliability.RELIABLE,
                            NearFieldProximityGuard.TOPIC,
                        )
                    }
                }
            },
        ).apply {
            enabled = config.enableNearFieldEchoGate
        }
        proximityGuard = guard

        roomEventsJob = scope.launch {
            room.events.collect { event ->
                when (event) {
                    is RoomEvent.DataReceived -> {
                        if (event.topic == NearFieldProximityGuard.TOPIC) {
                            val senderId = event.participant?.identity?.value.orEmpty()
                            guard.onPacketReceived(senderId, event.data)
                        }
                    }

                    is RoomEvent.ParticipantDisconnected -> {
                        guard.removePeer(event.participant.identity?.value.orEmpty())
                    }

                    else -> Unit
                }
            }
        }
    }

    /** Live runtime toggles. */
    fun setCaptureAhsEnabled(enabled: Boolean) {
        captureProcessor.enabled = enabled
    }

    fun setNeuralAhsEnabled(enabled: Boolean) {
        captureProcessor.useNeuralAhs = enabled
    }

    fun setFrequencyShiftHz(shiftHz: Double) {
        captureProcessor.frequencyShiftHz = shiftHz
    }

    fun setRenderGuardEnabled(enabled: Boolean) {
        renderProcessor.enabled = enabled
    }

    fun setNearFieldEchoGateEnabled(enabled: Boolean) {
        proximityGuard?.enabled = enabled
    }

    /** Human-readable near-field status for diagnostics / UI. */
    fun nearFieldSummary(): String = proximityGuard?.nearFieldSummary() ?: "近场回声门控：未绑定房间"

    /** Detach from the current [Room] without destroying audio processors. */
    fun detach() {
        roomEventsJob?.cancel()
        roomEventsJob = null
        attachedRoom = null
        attachedScope = null
        proximityGuard = null
    }

    /** Release native ONNX Runtime resources and detach from the room. */
    fun release() {
        detach()
        captureProcessor.release()
        renderProcessor.release()
    }

    override fun close() = release()

    companion object {
        const val VERSION = AhsConfig.VERSION

        /**
         * Create an [AhsEngine] loading the bundled `neural_ahs_v2.onnx` model from [context] assets.
         */
        fun create(
            context: Context,
            config: AhsConfig = AhsConfig(),
            onNearFieldEvent: ((NearFieldPeerEvent) -> Unit)? = null,
            onFrameMetrics: ((AhsFrameMetrics) -> Unit)? = null,
        ): AhsEngine {
            val modelBytes = if (config.enableNeuralAhs) {
                runCatching {
                    context.applicationContext.assets.open(config.modelAssetPath).use { it.readBytes() }
                }.getOrNull()
            } else {
                null
            }
            return AhsEngine(config, modelBytes, onNearFieldEvent, onFrameMetrics)
        }
    }
}
