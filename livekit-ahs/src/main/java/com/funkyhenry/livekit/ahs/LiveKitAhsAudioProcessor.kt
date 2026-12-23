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

import io.livekit.android.audio.AudioProcessorInterface
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Production LiveKit [AudioProcessorInterface] implementation backing [AhsEngine].
 *
 * Processes 10 ms FloatS16 PCM buffers synchronously in-place on WebRTC's audio thread with zero
 * buffer retention and no disk/network I/O.
 */
class LiveKitAhsAudioProcessor(
    private val direction: String,
    enabled: Boolean = true,
    private val renderGuard: Boolean = false,
    frequencyShiftHz: Double = if (renderGuard) 0.0 else 4.0,
    private val neuralModelBytes: ByteArray? = null,
    useNeuralAhs: Boolean = !renderGuard && neuralModelBytes != null,
    private val captureDuckDbProvider: ((Double) -> Double)? = null,
    private val onFrameMetrics: ((AhsFrameMetrics) -> Unit)? = null,
) : AudioProcessorInterface {
    @Volatile
    var enabled: Boolean = enabled

    @Volatile
    var frequencyShiftHz: Double = frequencyShiftHz

    @Volatile
    var useNeuralAhs: Boolean = useNeuralAhs

    private var rate = 0
    private var core: AhsCore? = null
    private var neuralCore: NeuralAhsCore? = null
    private var neuralBuf = FloatArray(0)
    private var currentDuckDb = 0.0
    private var appliedEnabled = enabled
    private var appliedShiftHz = frequencyShiftHz
    private var appliedNeural = useNeuralAhs

    override fun isEnabled(): Boolean = enabled

    override fun getName(): String = "livekit_ahs_$direction"

    override fun initializeAudioProcessing(sampleRateHz: Int, numChannels: Int) {
        rate = sampleRateHz
        resetCore()
    }

    override fun resetAudioProcessing(newRate: Int) {
        rate = newRate
        resetCore()
    }

    fun release() {
        neuralCore?.close()
        neuralCore = null
        core = null
    }

    private fun resetCore() {
        appliedEnabled = enabled
        appliedShiftHz = frequencyShiftHz
        appliedNeural = useNeuralAhs && !renderGuard && neuralModelBytes != null
        neuralCore?.close()
        neuralCore = null
        core = null
        currentDuckDb = 0.0
        if (!appliedEnabled || rate <= 0) return

        if (appliedNeural && rate in setOf(16000, 32000, 48000)) {
            val bytes = neuralModelBytes
            if (bytes != null) {
                neuralCore = runCatching { NeuralAhsCore(rate, bytes, appliedShiftHz) }.getOrNull()
                if (neuralCore != null) {
                    neuralBuf = FloatArray(rate / 100)
                    return
                }
            }
        }
        core = if (rate in setOf(16000, 32000, 48000)) {
            AhsCore(
                sampleRate = rate,
                renderGuard = renderGuard,
                frequencyShiftHz = if (renderGuard) 0.0 else appliedShiftHz,
            )
        } else {
            null
        }
    }

    override fun processAudio(numBands: Int, numFrames: Int, buffer: ByteBuffer) {
        val started = System.nanoTime()
        val wantNeural = useNeuralAhs && !renderGuard && neuralModelBytes != null
        if (enabled != appliedEnabled || frequencyShiftHz != appliedShiftHz || wantNeural != appliedNeural) {
            resetCore()
        }
        val processEnabled = appliedEnabled
        val activeNeural = neuralCore
        val valid = numFrames > 0 && rate > 0 && numFrames == rate / 100 &&
            buffer.remaining() / 4 >= numFrames && !buffer.isReadOnly
        if (!valid) return

        val native = buffer.order(ByteOrder.nativeOrder())
        val start = native.position()
        var frameInputEnergy = 0.0
        var frameOutputEnergy = 0.0
        var state = if (!processEnabled) "BYPASS" else "NORMAL"
        var effectiveGainDb = 0.0

        if (processEnabled && activeNeural != null) {
            for (i in 0 until numFrames) {
                val raw = native.getFloat(start + i * 4)
                val input = if (raw.isFinite()) raw / 32768f else 0f
                neuralBuf[i] = input
                frameInputEnergy += input.toDouble() * input
            }
            activeNeural.processFrame(neuralBuf, numFrames)
            val inputDbfs = dbfs(frameInputEnergy, numFrames)
            val targetDuck = captureDuckDbProvider?.invoke(inputDbfs) ?: 0.0
            val prevDuck = currentDuckDb
            currentDuckDb = if (targetDuck < prevDuck) {
                (prevDuck - 12.0).coerceAtLeast(targetDuck)
            } else {
                (prevDuck + 6.0).coerceAtMost(targetDuck)
            }
            val startGain = 10.0.pow(prevDuck / 20.0).toFloat()
            val endGain = 10.0.pow(currentDuckDb / 20.0).toFloat()
            val applyDuck = prevDuck < -0.05 || currentDuckDb < -0.05
            val invFrames = 1f / numFrames
            for (i in 0 until numFrames) {
                val gain = if (applyDuck) startGain + (endGain - startGain) * ((i + 1) * invFrames) else 1f
                val output = neuralBuf[i] * gain
                native.putFloat(start + i * 4, output * 32768f)
                frameOutputEnergy += output.toDouble() * output
            }
            effectiveGainDb = currentDuckDb
            state = if (currentDuckDb <= -6.0) "ECHO_GATE" else activeNeural.stateName
        } else {
            val activeCore = if (processEnabled) core else null
            for (i in 0 until numFrames) {
                val raw = native.getFloat(start + i * 4)
                val input = if (raw.isFinite()) raw / 32768f else 0f
                val output = activeCore?.processSample(input) ?: input
                if (activeCore != null || !raw.isFinite()) {
                    native.putFloat(start + i * 4, output * 32768f)
                }
                frameInputEnergy += input.toDouble() * input
                frameOutputEnergy += output.toDouble() * output
            }
            if (activeCore != null) {
                state = activeCore.state.name
                effectiveGainDb = activeCore.gainDb
            }
        }

        val callback = onFrameMetrics
        if (callback != null) {
            val durationUs = (System.nanoTime() - started) / 1000L
            callback(
                AhsFrameMetrics(
                    direction = direction,
                    state = state,
                    inputDbfs = dbfs(frameInputEnergy, numFrames),
                    outputDbfs = dbfs(frameOutputEnergy, numFrames),
                    gainDb = effectiveGainDb,
                    processingUs = durationUs,
                    sampleRate = rate,
                ),
            )
        }
    }

    private fun dbfs(energy: Double, count: Int): Double {
        if (count <= 0) return -120.0
        val rms = sqrt(energy / count)
        return if (rms <= 1e-6) -120.0 else 20.0 * log10(rms)
    }
}
