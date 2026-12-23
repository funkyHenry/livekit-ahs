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

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sin

class NearFieldProximityGuardTest {

    @Test
    fun detectsDirectSameRoomSpeechAndSyncsPeer() {
        val eventsA = mutableListOf<Pair<String, Boolean>>()
        val eventsB = mutableListOf<Pair<String, Boolean>>()
        lateinit var guardA: NearFieldProximityGuard
        lateinit var guardB: NearFieldProximityGuard

        guardA = NearFieldProximityGuard(
            localIdentity = "dev-a",
            onStateChanged = { peer, nf, _, _ -> eventsA.add(peer to nf) },
            onSendSync = { pkt -> guardB.onPacketReceived("dev-a", pkt) },
        )
        guardB = NearFieldProximityGuard(
            localIdentity = "dev-b",
            onStateChanged = { peer, nf, _, _ -> eventsB.add(peer to nf) },
            onSendSync = { pkt -> guardA.onPacketReceived("dev-b", pkt) },
        )

        // Simulate 1.6 seconds (160 frames of 10 ms) of speech heard simultaneously by both mics
        for (f in 0 until 160) {
            val speechDb = -40.0 + 18.0 * sin(2.0 * Math.PI * f / 28.0)
            guardA.onAudioFrame("render", -90.0)
            guardB.onAudioFrame("render", -90.0)
            val pktA = guardA.onAudioFrame("capture", speechDb)
            val pktB = guardB.onAudioFrame("capture", speechDb - 3.0)
            if (pktA != null) guardB.onPacketReceived("dev-a", pktA)
            if (pktB != null) guardA.onPacketReceived("dev-b", pktB)
        }

        assertTrue("Guard A should detect dev-b as near-field", guardA.isPeerNearField("dev-b"))
        assertTrue("Guard B should detect dev-a as near-field", guardB.isPeerNearField("dev-a"))
        assertEquals(true, eventsA.last().second)
        assertEquals(true, eventsB.last().second)
    }

    @Test
    fun detectsCrossDeviceEchoReturnWhenPeerSpeakerReachesLocalMic() {
        val syncPackets = mutableListOf<ByteArray>()
        val guardA = NearFieldProximityGuard(
            localIdentity = "dev-a",
            onStateChanged = { _, _, _, _ -> },
            onSendSync = { syncPackets.add(it) },
        )
        val guardB = NearFieldProximityGuard(
            localIdentity = "dev-b",
            onStateChanged = { _, _, _, _ -> },
            onSendSync = {},
        )

        // dev-b plays audio (render active, mic silenced by B's own AEC)
        // dev-a's speaker is silent (-90 dB), but dev-a's mic picks up dev-b's speaker 40 ms later
        val renderHistory = DoubleArray(200) { -90.0 }
        for (f in 0 until 180) {
            val bRender = -35.0 + 16.0 * sin(2.0 * Math.PI * f / 24.0)
            renderHistory[f] = bRender
            val aCapture = if (f >= 4) renderHistory[f - 4] - 10.0 else -90.0

            guardA.onAudioFrame("render", -90.0)
            guardA.onAudioFrame("capture", aCapture)
            guardB.onAudioFrame("render", bRender)
            val pktB = guardB.onAudioFrame("capture", -75.0)
            if (pktB != null) guardA.onPacketReceived("dev-b", pktB)
        }

        assertTrue("Guard A should detect cross-device echo from dev-b speaker", guardA.isPeerNearField("dev-b"))
        assertTrue("Guard A should emit symmetry sync packet for dev-b", syncPackets.isNotEmpty())
        guardB.onPacketReceived("dev-a", syncPackets.first())
        assertTrue("Guard B should mirror near-field state via sync", guardB.isPeerNearField("dev-a"))
    }

    @Test
    fun doesNotTriggerForUncorrelatedRemoteParticipant() {
        val guardA = NearFieldProximityGuard(
            localIdentity = "dev-a",
            onStateChanged = { _, _, _, _ -> },
            onSendSync = {},
        )
        val guardC = NearFieldProximityGuard(
            localIdentity = "dev-c",
            onStateChanged = { _, _, _, _ -> },
            onSendSync = {},
        )

        // Independent speech rhythms in different rooms
        for (f in 0 until 200) {
            val speechA = -40.0 + 15.0 * sin(2.0 * Math.PI * f / 19.0)
            val speechC = -40.0 + 15.0 * sin(2.0 * Math.PI * f / 53.0 + 1.2)
            guardA.onAudioFrame("render", -90.0)
            guardC.onAudioFrame("render", -90.0)
            guardA.onAudioFrame("capture", speechA)
            val pktC = guardC.onAudioFrame("capture", speechC)
            if (pktC != null) guardA.onPacketReceived("dev-c", pktC)
        }

        assertFalse("Uncorrelated remote participant must not trigger near-field", guardA.isPeerNearField("dev-c"))
    }

    @Test
    fun captureEchoGateDucksEchoTailAndPassesDoubleTalk() {
        var fakeNow = 1000L
        val guardA = NearFieldProximityGuard(
            localIdentity = "dev-a",
            onStateChanged = { _, _, _, _ -> },
            onSendSync = {},
            nowMsProvider = { fakeNow },
        )
        val guardB = NearFieldProximityGuard(
            localIdentity = "dev-b",
            onStateChanged = { _, _, _, _ -> },
            onSendSync = {},
            nowMsProvider = { fakeNow },
        )

        // Confirm dev-a and dev-b are near-field via direct speech
        for (f in 0 until 160) {
            fakeNow += 10L
            val speechDb = -35.0 + 16.0 * sin(2.0 * Math.PI * f / 24.0)
            guardA.onAudioFrame("render", -90.0)
            guardB.onAudioFrame("render", -90.0)
            guardA.onAudioFrame("capture", speechDb)
            val pktB = guardB.onAudioFrame("capture", speechDb - 2.0)
            if (pktB != null) guardA.onPacketReceived("dev-b", pktB)
        }
        assertTrue(guardA.isPeerNearField("dev-b"))

        // Now dev-b plays dev-a's voice at -20 dBFS
        for (f in 0 until 6) {
            fakeNow += 10L
            guardB.onAudioFrame("render", -20.0)
            val pktB = guardB.onAudioFrame("capture", -75.0)
            if (pktB != null) guardA.onPacketReceived("dev-b", pktB)
        }

        // Case 1: dev-a stopped speaking, mic only picks up -36 dBFS echo from dev-b's speaker -> duck -24 dB
        assertEquals(-24.0, guardA.targetCaptureDuckDb(-36.0), 0.1)

        // Case 2: dev-a speaks over dev-b's speaker (double-talk at -21 dBFS) -> 0 dB pass-through
        assertEquals(0.0, guardA.targetCaptureDuckDb(-21.0), 0.1)

        // Case 3: dev-b stops playing and hold expires -> 0 dB pass-through
        fakeNow += 700L
        assertEquals(0.0, guardA.targetCaptureDuckDb(-36.0), 0.1)

        // Case 4: dev-a plays dev-b's voice loudly so dev-a's own AEC silences dev-a's mic (-75 dBFS)
        // for 8 seconds -> must NOT falsely release near-field as left_room!
        for (f in 0 until 800) {
            fakeNow += 10L
            val bSpeech = -25.0 + 12.0 * sin(2.0 * Math.PI * f / 21.0)
            guardA.onAudioFrame("render", bSpeech)
            guardA.onAudioFrame("capture", -75.0)
            guardB.onAudioFrame("render", -90.0)
            val pktB = guardB.onAudioFrame("capture", bSpeech)
            if (pktB != null) guardA.onPacketReceived("dev-b", pktB)
        }
        assertTrue("Local AEC muting local mic during playback must not trigger false left_room", guardA.isPeerNearField("dev-b"))
    }
}
