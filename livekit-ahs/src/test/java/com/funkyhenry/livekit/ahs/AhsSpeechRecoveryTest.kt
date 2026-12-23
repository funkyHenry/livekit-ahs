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
import kotlin.math.abs
import kotlin.math.sin

/** Human speech is a negative example, not a substitute for the PDC680 acoustic loop. */
class AhsSpeechRecoveryTest {
    @Test fun recordedSpeechAtDifferentLevelsDoesNotTriggerOverallProtection() {
        for (rate in listOf(16000, 32000, 48000)) {
            for (level in listOf(0.25f, 1.0f, 2.0f)) {
                for (render in listOf(false, true)) {
                    val core = AhsCore(rate, renderGuard = render)
                    var minimumGain = 0.0
                    var triggers = ""
                    var previous = core.state
                    for ((i, sample) in speech(rate, level).withIndex()) {
                        val output = core.processSample(sample)
                        assertTrue(output.isFinite())
                        minimumGain = minOf(minimumGain, core.gainDb)
                        if (core.state == AhsCore.State.PROTECT && previous != core.state) {
                            triggers += " at=${i.toDouble() / rate} hz=${core.candidateHz} fraction=${core.tonalFraction}" +
                                " prominence=${core.prominenceDb} evidence=${core.candidateEvidenceMs} reason=${core.protectionReason}"
                        }
                        previous = core.state
                    }
                    assertEquals("speech rate=$rate level=$level render=$render$triggers", 0.0, minimumGain, 1e-9)
                }
            }
        }
    }

    @Test fun recordedSpeechAfterFeedbackAllowsRecoveryWhileTalkingContinues() {
        for (rate in listOf(16000, 32000, 48000)) {
            for (render in listOf(false, true)) {
                val core = AhsCore(rate, renderGuard = render)
                exciteProtection(core, rate)
                var recovered = false
                var reentries = 0
                var previous = core.state
                for ((i, sample) in speech(rate, 1f).withIndex()) {
                    core.processSample(sample)
                    if (previous != AhsCore.State.PROTECT && core.state == AhsCore.State.PROTECT) reentries++
                    if (i >= rate * 8 && core.gainDb > -0.5) recovered = true
                    previous = core.state
                }
                assertEquals("speech reentries rate=$rate render=$render", 0, reentries)
                assertTrue("speech must allow recovery rate=$rate render=$render gain=${core.gainDb}", recovered)
                assertTrue("final speech gain=${core.gainDb}", core.gainDb > -0.5)
            }
        }
    }

    @Test fun isolatedShortTonesDoNotResetClearProgressOrRestartProtection() {
        for (rate in listOf(16000, 32000, 48000)) {
            for (burstMs in listOf(10, 30, 70)) {
                val core = AhsCore(rate, renderGuard = true)
                exciteProtection(core, rate)
                var reentries = 0
                var previous = core.state
                repeat(rate * 12) { i ->
                    val inBurst = i % (rate / 2) < rate * burstMs / 1000
                    core.processSample(if (inBurst) (0.15 * sin(2 * PI * 400 * i / rate)).toFloat() else 0f)
                    if (previous != AhsCore.State.PROTECT && core.state == AhsCore.State.PROTECT) reentries++
                    previous = core.state
                }
                assertEquals("short tone reentries rate=$rate", 0, reentries)
                assertTrue("short tones must not block recovery rate=$rate gain=${core.gainDb}", core.gainDb > -0.1)
            }
        }
    }

    @Test fun sustainedFeedbackMixedWithSpeechStillProtectsAndThenRecovers() {
        val rate = 16000
        val samples = speech(rate, 0.25f)
        for (render in listOf(false, true)) {
            val core = AhsCore(rate, renderGuard = render)
            var phase = 0.0
            var protected = false
            for ((i, sample) in samples.withIndex()) {
                phase += 2 * PI * (1600 + i / (rate / 5) % 6 * 450) / rate
                val feedback = if (i < rate * 4) (0.5 * sin(phase)).toFloat() else 0f
                core.processSample(sample + feedback)
                if (i in rate * 2 until rate * 4 && core.gainDb < -17) protected = true
            }
            assertTrue("speech plus feedback must protect render=$render", protected)
            repeat(rate * 3) { core.processSample(0f) }
            assertTrue("feedback ended gain=${core.gainDb}", core.gainDb > -0.5)
        }
    }

    private fun exciteProtection(core: AhsCore, rate: Int) {
        // Switch frequency every 200 ms so capture also exercises residual protection.
        var phase = 0.0
        repeat(rate * 2) { i ->
            phase += 2 * PI * (1600 + (i / (rate / 5) % 6) * 450) / rate
            core.processSample((0.2 * sin(phase)).toFloat())
        }
        assertEquals(AhsCore.State.PROTECT, core.state)
        assertTrue(core.gainDb < -17.0)
    }

    private fun speech(rate: Int, level: Float): FloatArray {
        val bytes = checkNotNull(javaClass.getResourceAsStream("/speech/jfk.wav")).use { it.readBytes() }
        val wav = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        require(String(bytes, 0, 4, Charsets.US_ASCII) == "RIFF" && String(bytes, 8, 4, Charsets.US_ASCII) == "WAVE")
        var offset = 12
        var dataOffset = 0
        var dataSize = 0
        var sourceRate = 0
        while (offset + 8 <= bytes.size) {
            val id = String(bytes, offset, 4, Charsets.US_ASCII)
            val size = wav.getInt(offset + 4)
            require(size >= 0 && offset + 8L + size <= bytes.size)
            if (id == "fmt ") {
                require(wav.getShort(offset + 8).toInt() == 1 && wav.getShort(offset + 10).toInt() == 1)
                require(wav.getShort(offset + 22).toInt() == 16)
                sourceRate = wav.getInt(offset + 12)
            }
            if (id == "data") { dataOffset = offset + 8; dataSize = size }
            offset += 8 + size + size % 2
        }
        require(sourceRate == 16000 && dataSize > 0)
        val source = FloatArray(dataSize / 2) { wav.getShort(dataOffset + it * 2) / 32768f }
        val peak = source.maxOf { abs(it) }
        return FloatArray((source.size.toLong() * rate / sourceRate).toInt()) { i ->
            val position = i.toDouble() * sourceRate / rate
            val index = position.toInt()
            val fraction = (position - index).toFloat()
            ((source[index] * (1 - fraction) + source[minOf(index + 1, source.lastIndex)] * fraction) * level / peak).coerceIn(-1f, 1f)
        }
    }
}
