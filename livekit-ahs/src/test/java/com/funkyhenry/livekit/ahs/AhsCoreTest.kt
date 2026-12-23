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
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.random.Random

class AhsCoreTest {
    @Test fun loudNoiseAndHarmonicStacksDoNotEngageOverallProtection() {
        val rate = 16000
        for (render in listOf(false, true)) {
            val core = AhsCore(rate, renderGuard = render)
            val random = Random(41)
            repeat(rate * 3) {
                core.processSample((random.nextFloat() - 0.5f) * 1.2f)
                assertEquals(0.0, core.gainDb, 1e-9)
            }
            repeat(rate * 3) { i ->
                var input = 0.0
                for (harmonic in 1..4) input += 0.12 * sin(2 * PI * 400 * harmonic * i / rate)
                core.processSample(input.toFloat())
                assertEquals(0.0, core.gainDb, 1e-9)
            }
            assertEquals(0, core.activeNotches)
        }
    }

    @Test fun captureNotchFollowsDriftWithoutGrowingACollectionOfStaleFilters() {
        val rate = 48000
        val core = AhsCore(rate)
        var phase = 0.0
        var before = 0.0
        var after = 0.0
        repeat(rate * 4) { i ->
            phase += 2 * PI * (1800.0 + 180.0 * i / rate) / rate
            val input = (0.2 * sin(phase)).toFloat()
            val output = core.processSample(input)
            assertTrue(output.isFinite() && kotlin.math.abs(output) <= 1f)
            if (i >= rate * 3) {
                before += input.toDouble() * input
                after += output.toDouble() * output
            }
        }
        assertEquals(1, core.activeNotches)
        assertTrue("frequencies=${core.notchFrequencies()}", kotlin.math.abs(core.notchFrequencies().single() - 2520.0) < 70.0)
        assertTrue("ratio=${after / before}", after < before * 0.08)
    }

    @Test fun intermittentMovingToneKeepsPlaybackProtectionUntilRiskClears() {
        for (rate in listOf(16000, 32000, 48000)) {
            val core = AhsCore(rate, renderGuard = true)
            var phase = 0.0
            var firstProtection = -1
            // 300 ms of tone followed by 120 ms gaps exceeded v1's 80 ms
            // continuity limit. Drift also moves the notch/track center.
            repeat(rate * 4) { i ->
                phase += 2 * PI * (1800.0 + 100.0 * i / rate) / rate
                val input = if (i % (rate * 42 / 100) < rate * 3 / 10) (0.15 * sin(phase)).toFloat() else 0f
                core.processSample(input)
                if (firstProtection < 0 && core.state == AhsCore.State.PROTECT) firstProtection = i
                if (i > rate * 2) assertTrue("rate=$rate i=$i gain=${core.gainDb}", core.gainDb <= -11.0)
            }
            assertTrue("rate=$rate firstProtection=$firstProtection", firstProtection in 0..rate * 12 / 10)
            assertTrue("rapid attenuation rate=$rate gain=${core.gainDb}", core.gainDb < -17.0)
            repeat(rate) { core.processSample(0f) }
            assertEquals(AhsCore.State.PROTECT, core.state)
            assertTrue(core.gainDb < -17.0)
            repeat(rate * 9) { core.processSample(0f) }
            assertEquals(AhsCore.State.NORMAL, core.state)
            assertTrue(core.gainDb > -0.1)
        }
    }

    @Test fun persistentResidualStartsLightProtectionThenEscalatesToStrongProtection() {
        val rate = 16000
        val core = AhsCore(rate, renderGuard = true)
        var phase = 0.0
        var lightProtectionSample = -1
        var firstTargetGainDb = 0.0
        var strongProtectionSample = -1
        repeat(rate * 2) { i ->
            phase += 2 * PI * 2100 / rate
            val amplitude = if (i < rate * 11 / 10) 0.04 else 0.15
            core.processSample((amplitude * sin(phase)).toFloat())
            if (lightProtectionSample < 0 && core.state == AhsCore.State.PROTECT) {
                lightProtectionSample = i
                firstTargetGainDb = core.targetGainDb
            }
            if (core.targetGainDb <= -17.0 && strongProtectionSample < 0) strongProtectionSample = i
        }
        assertTrue("lightProtectionSample=$lightProtectionSample", lightProtectionSample in rate * 4 / 10..rate)
        assertEquals(-6.0, firstTargetGainDb, 0.1)
        assertTrue("strongProtectionSample=$strongProtectionSample", strongProtectionSample > lightProtectionSample)
        assertTrue("strongProtectionSample=$strongProtectionSample", strongProtectionSample in rate * 11 / 10..rate * 15 / 10)
    }

    @Test fun loudConfirmedNarrowbandRiskCanSkipLightProtection() {
        for (rate in listOf(16000, 32000, 48000)) {
            val core = AhsCore(rate, renderGuard = true)
            var firstTarget: Double? = null
            repeat(rate) { i ->
                core.processSample((0.15 * sin(2 * PI * 2100 * i / rate)).toFloat())
                if (firstTarget == null && core.targetGainDb < -0.1) firstTarget = core.targetGainDb
            }
            assertEquals("rate=$rate", -18.0, checkNotNull(firstTarget), 0.1)
        }
    }

    @Test fun effectiveLightProtectionDoesNotEscalateJustBecauseTimePasses() {
        val rate = 16000
        val core = AhsCore(rate, renderGuard = true)
        repeat(rate * 4) { i -> core.processSample((0.04 * sin(2 * PI * 2100 * i / rate)).toFloat()) }
        assertEquals(-6.0, core.targetGainDb, 0.1)
        assertEquals(AhsCore.State.PROTECT, core.state)
    }

    @Test fun captureDoesNotLowerOverallGainWhenNotchRemovesTheNarrowbandRisk() {
        for (rate in listOf(16000, 32000, 48000)) {
            val core = AhsCore(rate)
            var before = 0.0
            var after = 0.0
            repeat(rate * 3) { i ->
                val x = (0.15 * sin(2 * PI * 2100 * i / rate)).toFloat()
                val y = core.processSample(x)
                assertEquals("effective notch rate=$rate", 0.0, core.targetGainDb, 1e-9)
                if (i >= rate * 2) {
                    before += x.toDouble() * x
                    after += y.toDouble() * y
                }
            }
            assertTrue("post-notch ratio rate=$rate: ${after / before}", after / before < 0.01)
        }
    }

    @Test fun changingFeedbackModesEscalateCaptureGainWithoutOneLongTrack() {
        val rate = 16000
        val core = AhsCore(rate)
        var phase = 0.0
        var minimumGain = 0.0
        repeat(rate * 3) { i ->
            val mode = (i / (rate / 5)) % 6
            phase += 2 * PI * (1600 + mode * 450) / rate
            val output = core.processSample((0.2 * sin(phase)).toFloat())
            assertTrue(output.isFinite())
            minimumGain = minOf(minimumGain, core.gainDb)
        }
        assertTrue("gain=$minimumGain risk=${core.riskScore}", minimumGain < -17.0)
        assertEquals(AhsCore.State.PROTECT, core.state)
        assertTrue("Attenuation must not mute the stream", core.gain > 0.12)
    }

    @Test fun playbackHoldSurvivesBroadbandGapAndReattacksDuringRecovery() {
        val rate = 16000
        val core = AhsCore(rate, renderGuard = true)
        repeat(rate) { i -> core.processSample((0.15 * sin(2 * PI * 2000 * i / rate)).toFloat()) }
        val random = Random(19)
        repeat(rate * 3 / 2) { core.processSample((random.nextFloat() - 0.5f) * 0.6f) }
        assertEquals(AhsCore.State.PROTECT, core.state)
        assertTrue("The initial protection step must stay engaged across the hold", core.gainDb <= -5.0)
        repeat(rate * 2) { core.processSample(0f) }
        assertEquals(AhsCore.State.RECOVER, core.state)
        repeat(rate / 5) { i -> core.processSample((0.15 * sin(2 * PI * 3300 * i / rate)).toFloat()) }
        assertTrue("Brief tonal evidence must not immediately restart protection", core.state != AhsCore.State.PROTECT)
        repeat(rate) { i -> core.processSample((0.15 * sin(2 * PI * 3300 * i / rate)).toFloat()) }
        assertEquals(AhsCore.State.PROTECT, core.state)
        assertTrue("gain=${core.gainDb}", core.gainDb < -17.0)
        assertEquals("SUSTAINED_RECOVERY_RISK", core.protectionReason)
    }

    @Test fun isolatedShortBurstsDoNotAccumulateThroughLongGaps() {
        val rate = 16000
        for (render in listOf(false, true)) {
            val core = AhsCore(rate, renderGuard = render)
            repeat(6) {
                repeat(rate * 7 / 100) { i -> core.processSample((0.15 * sin(2 * PI * 2100 * i / rate)).toFloat()) }
                repeat(rate / 2) { core.processSample(0f) }
            }
            assertEquals(0, core.activeNotches)
            assertEquals(0.0, core.gainDb, 1e-9)
        }
    }

    @Test fun broadbandNoisePassesWithoutSuppression() {
        val core = AhsCore(48000)
        val random = Random(7)
        repeat(48000 * 2) {
            val input = (random.nextFloat() - 0.5f) * 0.12f
            assertEquals(input, core.processSample(input), 1e-7f)
        }
        assertEquals(AhsCore.State.NORMAL, core.state)
        assertEquals(0, core.activeNotches)
    }

    @Test fun growingFeedbackIsAttenuatedAndSilenceReleasesFilters() {
        for (rate in listOf(16000, 32000, 48000)) {
            val core = AhsCore(rate)
            var inputEnergy = 0.0
            var outputEnergy = 0.0
            repeat(rate * 3) { i ->
                val envelope = (i.toDouble() / rate).coerceIn(0.01, 0.2)
                val input = (envelope * sin(2 * PI * 1837 * i / rate)).toFloat()
                val output = core.processSample(input)
                assertTrue(output.isFinite())
                if (i > rate * 2) {
                    inputEnergy += input.toDouble() * input
                    outputEnergy += output.toDouble() * output
                }
            }
            assertTrue("rate=$rate, ratio=${outputEnergy / inputEnergy}", outputEnergy < inputEnergy * 0.04)
            assertTrue(core.activeNotches > 0)
            repeat(rate * 10) { core.processSample(0f) }
            assertEquals(AhsCore.State.NORMAL, core.state)
            assertEquals(0, core.activeNotches)
        }
    }

    @Test fun shortTonesAndVoicedHarmonicsDoNotTriggerFilters() {
        val rate = 16000
        val core = AhsCore(rate)
        repeat(rate / 10) { i -> core.processSample((0.1 * sin(2 * PI * 2000 * i / rate)).toFloat()) }
        repeat(rate) { core.processSample(0f) }
        assertEquals(0, core.activeNotches)
        repeat(rate * 2) { i ->
            var value = 0.0
            for (harmonic in 1..4) value += 0.025 * sin(2 * PI * 400 * harmonic * i / rate)
            core.processSample(value.toFloat())
        }
        assertEquals(0, core.activeNotches)
    }

    @Test fun delayedResonantFeedbackLoopStabilizes() {
        val rate = 16000
        fun run(enabled: Boolean): Double {
            val core = AhsCore(rate)
            val delay = FloatArray(rate / 20)
            val omega = 2 * PI * 2000 / rate
            val alpha = sin(omega) / 12
            val b0 = alpha / (1 + alpha)
            val a1 = -2 * cos(omega) / (1 + alpha)
            val a2 = (1 - alpha) / (1 + alpha)
            var z1 = 0.0
            var z2 = 0.0
            var result = 0.0
            repeat(rate * 15) { i ->
                val index = i % delay.size
                val seed = if (i < rate / 10) 0.001 * sin(omega * i) else 0.0
                val input = (seed + 1.3 * delay[index]).coerceIn(-1.0, 1.0).toFloat()
                val output = if (enabled) core.processSample(input) else input
                val filtered = b0 * output + z1
                z1 = -a1 * filtered + z2
                z2 = -b0 * output - a2 * filtered
                delay[index] = filtered.toFloat()
                if (i > rate * 10) result += output.toDouble() * output
            }
            return result / (rate * 5)
        }
        val baseline = run(false)
        val protected = run(true)
        assertTrue("baseline=$baseline", baseline > 0.01)
        assertTrue("baseline=$baseline protected=$protected", protected < baseline * 0.01)
    }

    @Test fun renderGuardUsesGainInsteadOfNotchFilters() {
        val core = AhsCore(16000, renderGuard = true)
        repeat(32000) { i -> core.processSample((0.1 * sin(2 * PI * 1700 * i / 16000)).toFloat()) }
        assertEquals(0, core.activeNotches)
        assertEquals(AhsCore.State.PROTECT, core.state)
        assertTrue(core.gainDb < -12.0)
    }

    @Test fun simultaneousFeedbackFrequenciesAreAttenuated() {
        val rate = 48000
        val core = AhsCore(rate)
        var before = 0.0
        var after = 0.0
        repeat(rate * 3) { i ->
            val input = (0.08 * sin(2 * PI * 1733 * i / rate) + 0.08 * sin(2 * PI * 2571 * i / rate)).toFloat()
            val output = core.processSample(input)
            if (i > rate * 2) {
                before += input.toDouble() * input
                after += output.toDouble() * output
            }
        }
        assertTrue("ratio=${after / before}", after < before * 0.04)
        assertTrue(core.activeNotches >= 2)
    }

    @Test fun adapterWritesBackFloatS16AndPreservesBufferPosition() {
        val processor = LiveKitAhsAudioProcessor("capture", enabled = true, frequencyShiftHz = 0.0)
        processor.initializeAudioProcessing(16000, 1)
        val buffer = ByteBuffer.allocateDirect(160 * 4 + 16).order(ByteOrder.nativeOrder())
        buffer.position(16)
        var ratio = 1.0
        repeat(200) { frame ->
            for (i in 0 until 160) buffer.putFloat(16 + i * 4, (3000 * sin(2 * PI * 1800 * (frame * 160 + i) / 16000)).toFloat())
            processor.processAudio(1, 160, buffer)
            assertEquals(16, buffer.position())
            if (frame == 199) ratio = kotlin.math.abs(buffer.getFloat(16 + 4).toDouble() / (3000 * sin(2 * PI * 1800 / 16000)))
        }
        assertTrue("ratio=$ratio", ratio < 0.2)
        processor.enabled = false
        buffer.putFloat(16, 1234f)
        processor.processAudio(1, 160, buffer)
        assertEquals(1234f, buffer.getFloat(16), 0f)
    }

    @Test fun adapterRejectsInvalidBuffersAndRecoversOnReset() {
        val events = mutableListOf<AhsFrameMetrics>()
        val processor = LiveKitAhsAudioProcessor("capture", enabled = true, frequencyShiftHz = 0.0, onFrameMetrics = events::add)
        processor.initializeAudioProcessing(48000, 1)
        val buffer = ByteBuffer.allocateDirect(480 * 4).order(ByteOrder.nativeOrder())
        buffer.putFloat(0, 1234f)
        processor.processAudio(3, 480, buffer.asReadOnlyBuffer())
        assertTrue(events.isEmpty())
        processor.resetAudioProcessing(16000)
        processor.processAudio(1, 160, buffer)
        assertEquals("NORMAL", events.last().state)
    }

    @Test fun adapterSanitizesNonFiniteSamplesAndCanBeReinitialized() {
        val events = mutableListOf<AhsFrameMetrics>()
        val processor = LiveKitAhsAudioProcessor("capture", enabled = true, frequencyShiftHz = 0.0, onFrameMetrics = events::add)
        processor.initializeAudioProcessing(16000, 1)
        val buffer = ByteBuffer.allocateDirect(160 * 4).order(ByteOrder.nativeOrder())
        buffer.putFloat(0, Float.NaN)
        buffer.putFloat(4, Float.POSITIVE_INFINITY)
        processor.processAudio(1, 160, buffer)
        for (i in 0 until 160) assertTrue(buffer.getFloat(i * 4).isFinite())
        processor.resetAudioProcessing(16000)
        processor.processAudio(1, 160, buffer)
        assertEquals("NORMAL", events.last().state)
        buffer.limit(8)
        val prevCount = events.size
        processor.processAudio(1, 160, buffer)
        assertEquals(prevCount, events.size)
        assertEquals(8, buffer.limit())
    }

    @Test fun upperBand48kHzFeedbackAbove10kHzIsSuppressed() {
        val rate = 48000
        for (render in listOf(false, true)) {
            val core = AhsCore(rate, renderGuard = render)
            var before = 0.0
            var after = 0.0
            repeat(rate * 2) { i ->
                val x = (0.18 * sin(2 * PI * 14500 * i / rate)).toFloat()
                val y = core.processSample(x)
                if (i >= rate) {
                    before += x.toDouble() * x
                    after += y.toDouble() * y
                }
            }
            assertTrue("14.5 kHz render=$render ratio=${after / before}", after / before < 0.05)
        }
    }

    @Test fun upperBandModeHoppingRetainsWindowEvidenceAndProtects() {
        val rate = 48000
        val core = AhsCore(rate, renderGuard = true)
        val modes = doubleArrayOf(3140.0, 2998.0, 3297.0, 2794.0)
        var phase = 0.0
        var minimumGain = 0.0
        repeat(rate * 2) { i ->
            val hz = modes[(i / (rate * 25 / 100)) % modes.size]
            phase += 2 * PI * hz / rate
            core.processSample((0.18 * sin(phase)).toFloat())
            minimumGain = minOf(minimumGain, core.gainDb)
        }
        assertTrue("mode hopping gain=$minimumGain", minimumGain < -17.0)
    }

    @Test fun frequencyShifterShiftsSineUpBy4HzAndPreservesEnergy() {
        val rate = 48000
        val core = AhsCore(rate, frequencyShiftHz = 4.0)
        // Use a brief 100 ms tone (below confirmation) or broadband+tone; check frequency shift via
        // quadrature demodulation at +4 Hz vs -4 Hz image on a 1000 Hz input during first 80 ms.
        var inEnergy = 0.0
        var outEnergy = 0.0
        var cosPlus = 0.0
        var sinPlus = 0.0
        var cosMinus = 0.0
        var sinMinus = 0.0
        val samples = rate * 7 / 20 // 350 ms; measure 250 ms (exact 2 cycles of 8 Hz separation)
        repeat(samples) { i ->
            val x = (0.15 * sin(2 * PI * 1000.0 * i / rate)).toFloat()
            val y = core.processSample(x).toDouble()
            if (i >= rate / 10) {
                inEnergy += x.toDouble() * x
                outEnergy += y * y
                val wp = 2 * PI * 1004.0 * i / rate
                val wm = 2 * PI * 996.0 * i / rate
                cosPlus += y * cos(wp)
                sinPlus += y * sin(wp)
                cosMinus += y * cos(wm)
                sinMinus += y * sin(wm)
            }
        }
        val plusMag = kotlin.math.hypot(cosPlus, sinPlus)
        val minusMag = kotlin.math.hypot(cosMinus, sinMinus)
        assertTrue("energy ratio=${outEnergy / inEnergy}", kotlin.math.abs(outEnergy / inEnergy - 1.0) < 0.05)
        assertTrue("SSB rejection ratio=${plusMag / minusMag}", plusMag > minusMag * 50.0)
    }
}
