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

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Strictly causal, stateful 16 kHz streaming Neural AHS v2.1 processor backed by ONNX Runtime.
 * Processes 10 ms frames (160 samples at 16 kHz; decimated/interpolated from 32/48 kHz)
 * with 16 ms exact-COLA Tukey-sine STFT (256-pt FFT, 129 bins) and 6 ms algorithmic overlap-add latency.
 * All mutable state belongs to the single WebRTC capture audio thread.
 */
class NeuralAhsCore(
    val sampleRate: Int,
    modelBytes: ByteArray,
    private val frequencyShiftHz: Double = 0.0,
) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val decimation = sampleRate / TARGET_RATE
    private val fft = SimpleRadix2Fft(N_FFT)
    private val window = FloatArray(WIN) { i ->
        when {
            i < OVERLAP -> sin(0.5 * PI * (i + 0.5) / OVERLAP).toFloat()
            i >= HOP -> cos(0.5 * PI * (i - HOP + 0.5) / OVERLAP).toFloat()
            else -> 1f
        }
    }

    // 16 kHz streaming buffers
    private val in16k = FloatArray(HOP)
    private val out16k = FloatArray(HOP)
    private val prevIn16k = FloatArray(OVERLAP)
    private val overlapBuf = FloatArray(OVERLAP)
    private var prevOut16kSample = 0f

    // 2nd-order Butterworth anti-aliasing LPF at 7.2 kHz (used before decimation from 32/48 kHz)
    private val preLpf = if (decimation > 1) AntiAliasLpf(sampleRate, 7200.0) else null
    private val postLpf = if (decimation > 1) AntiAliasLpf(sampleRate, 7200.0) else null
    private val shifter = if (abs(frequencyShiftHz) > 0.01) NeuralFreqShifter(sampleRate, frequencyShiftHz) else null

    // FFT + feature + ONNX pre-allocated buffers (zero-copy FloatBuffer I/O)
    private val real = DoubleArray(N_FFT)
    private val imag = DoubleArray(N_FFT)
    private val logMag = FloatArray(N_BINS)
    private val features = FloatArray(2 * N_BINS)
    private val hidden = FloatArray(HIDDEN)
    private val featBuf = FloatBuffer.wrap(features)
    private val hiddenBuf = FloatBuffer.wrap(hidden)
    private val rawMask = FloatArray(N_BINS) { 1f }
    private val smoothMask = FloatArray(N_BINS) { 1f }

    var minMaskDb = 0.0
        private set
    var meanMask = 1.0
        private set
    var suppressedBins = 0
        private set
    var stateName = "NEURAL"
        private set

    init {
        require(sampleRate in setOf(16000, 32000, 48000))
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(1)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelBytes, opts)
    }

    /** Process one 10 ms frame in-place (normalized [-1, 1] float samples). */
    fun processFrame(samples: FloatArray, numFrames: Int) {
        require(numFrames == sampleRate / 100)
        // 1. Anti-alias & decimate to 16 kHz (160 samples)
        if (decimation == 1) {
            samples.copyInto(in16k, 0, 0, HOP)
        } else {
            val lpf = preLpf!!
            var outIdx = 0
            for (i in 0 until numFrames) {
                val filtered = lpf.process(samples[i].toDouble()).toFloat()
                if (i % decimation == 0) {
                    in16k[outIdx++] = filtered
                }
            }
        }

        // 2. Build 256-sample (16 ms) analysis frame [prevIn16k(96) | in16k(160)], apply exact-COLA window
        for (i in 0 until OVERLAP) {
            real[i] = (prevIn16k[i] * window[i]).toDouble()
            imag[i] = 0.0
        }
        for (i in 0 until HOP) {
            val idx = OVERLAP + i
            real[idx] = (in16k[i] * window[idx]).toDouble()
            imag[idx] = 0.0
        }
        in16k.copyInto(prevIn16k, 0, HOP - OVERLAP, HOP)

        // 3. Forward 256-pt FFT
        fft.transform(real, imag, inverse = false)

        // 4. Compute exact log-mag + local prominence features matching train_and_export.py v2.1
        for (k in 0 until N_BINS) {
            val mag = sqrt(real[k] * real[k] + imag[k] * imag[k]).toFloat()
            logMag[k] = ln(mag + 1e-6f)
        }
        for (k in 0 until N_BINS) {
            var neighborSum = 0f
            var count = 0
            for (off in -PROM_RADIUS..PROM_RADIUS) {
                if (abs(off) <= 1) continue
                val idx = (k + off).coerceIn(0, N_BINS - 1)
                neighborSum += logMag[idx]
                count++
            }
            val prom = logMag[k] - neighborSum / count
            features[k] = (logMag[k] + 6f) / 6f
            features[N_BINS + k] = (prom / 4f).coerceIn(-2f, 4f)
        }

        // 5. Run single-frame stateful ONNX inference with zero-copy FloatBuffer I/O
        featBuf.rewind()
        hiddenBuf.rewind()
        val featTensor = OnnxTensor.createTensor(env, featBuf, FEATURE_SHAPE)
        val hiddenTensor = OnnxTensor.createTensor(env, hiddenBuf, HIDDEN_SHAPE)
        try {
            session.run(mapOf("features" to featTensor, "h_in" to hiddenTensor)).use { results ->
                (results[0] as OnnxTensor).floatBuffer.get(rawMask)
                (results[1] as OnnxTensor).floatBuffer.get(hidden)
            }
        } finally {
            featTensor.close()
            hiddenTensor.close()
        }

        // 6. Apply instant-attack / smooth-release spectral mask with conjugate symmetry
        var minM = 1f
        var sumM = 0.0
        var suppCount = 0
        for (k in 0 until N_BINS) {
            val target = rawMask[k].coerceIn(0.01f, 1f)
            val prev = smoothMask[k]
            val m = if (target < prev) target else prev + (target - prev) * 0.25f
            smoothMask[k] = m
            if (k in 6..120) {
                if (m < minM) minM = m
                if (m < 0.5f) suppCount++
                sumM += m
            }
            real[k] *= m.toDouble()
            imag[k] *= m.toDouble()
            if (k > 0 && k < N_BINS - 1) {
                val mirror = N_FFT - k
                real[mirror] = real[k]
                imag[mirror] = -imag[k]
            }
        }
        minMaskDb = 20.0 * log10(minM.toDouble().coerceAtLeast(1e-4))
        meanMask = sumM / (120 - 6 + 1)
        suppressedBins = suppCount
        stateName = if (suppCount >= 2 || minMaskDb <= -10.0) "NEURAL_SUPPRESS" else "NEURAL_NORMAL"

        // 7. Inverse 256-pt FFT + exact-COLA synthesis + overlap-add (6 ms algorithmic delay)
        fft.transform(real, imag, inverse = true)
        for (i in 0 until OVERLAP) {
            out16k[i] = overlapBuf[i] + (real[i] * window[i]).toFloat()
        }
        for (i in OVERLAP until HOP) {
            out16k[i] = (real[i] * window[i]).toFloat()
        }
        for (i in 0 until OVERLAP) {
            overlapBuf[i] = (real[HOP + i] * window[HOP + i]).toFloat()
        }

        // 8. Interpolate back to sampleRate + anti-imaging LPF + optional +4 Hz shift
        if (decimation == 1) {
            for (i in 0 until numFrames) {
                var y = out16k[i].toDouble()
                if (shifter != null) y = shifter.process(y)
                samples[i] = y.coerceIn(-1.0, 1.0).toFloat()
            }
        } else {
            val lpf = postLpf!!
            var prev = prevOut16kSample
            var idx = 0
            for (i in 0 until HOP) {
                val curr = out16k[i]
                for (sub in 0 until decimation) {
                    val frac = (sub + 1).toFloat() / decimation
                    val interp = prev + (curr - prev) * frac
                    var y = lpf.process(interp.toDouble())
                    if (shifter != null) y = shifter.process(y)
                    samples[idx++] = y.coerceIn(-1.0, 1.0).toFloat()
                }
                prev = curr
            }
            prevOut16kSample = prev
        }
    }

    override fun close() {
        session.close()
    }

    companion object {
        private const val TARGET_RATE = 16000
        private const val HOP = 160
        private const val WIN = 256
        private const val OVERLAP = WIN - HOP
        private const val N_FFT = 256
        private const val N_BINS = N_FFT / 2 + 1
        private const val HIDDEN = 48
        private const val PROM_RADIUS = 5
        private val FEATURE_SHAPE = longArrayOf(1L, 2L, N_BINS.toLong())
        private val HIDDEN_SHAPE = longArrayOf(1L, 1L, HIDDEN.toLong())
    }
}

private class AntiAliasLpf(rate: Int, cutoffHz: Double) {
    private val s1 = Biquad(rate, cutoffHz, 0.54119610)
    private val s2 = Biquad(rate, cutoffHz, 1.30656296)

    fun process(x: Double): Double = s2.process(s1.process(x))

    private class Biquad(rate: Int, cutoffHz: Double, q: Double) {
        private val b0: Double
        private val b1: Double
        private val b2: Double
        private val a1: Double
        private val a2: Double
        private var z1 = 0.0
        private var z2 = 0.0

        init {
            val omega = 2.0 * PI * cutoffHz / rate
            val c = cos(omega)
            val alpha = sin(omega) / (2.0 * q)
            val a0 = 1.0 + alpha
            b0 = (1.0 - c) * 0.5 / a0
            b1 = (1.0 - c) / a0
            b2 = b0
            a1 = -2.0 * c / a0
            a2 = (1.0 - alpha) / a0
        }

        fun process(x: Double): Double {
            val y = b0 * x + z1
            z1 = b1 * x - a1 * y + z2
            z2 = b2 * x - a2 * y
            return y
        }
    }
}

private class NeuralFreqShifter(sampleRate: Int, shiftHz: Double) {
    private val pathA = arrayOf(
        Ap2(0.47940086558884),
        Ap2(0.87621849353931),
        Ap2(0.976597589508199),
        Ap2(0.997499255935549),
    )
    private val pathB = arrayOf(
        Ap2(0.161758498367701),
        Ap2(0.733028932341491),
        Ap2(0.945349700329113),
        Ap2(0.990599156684529),
    )
    private var delayA = 0.0
    private val dCos = cos(2.0 * PI * shiftHz / sampleRate)
    private val dSin = sin(2.0 * PI * shiftHz / sampleRate)
    private var oscCos = 1.0
    private var oscSin = 0.0
    private var stepCount = 0

    fun process(x: Double): Double {
        var a = x
        for (stage in pathA) a = stage.process(a)
        val aDelayed = delayA
        delayA = a
        var b = x
        for (stage in pathB) b = stage.process(b)
        val out = aDelayed * oscCos + b * oscSin
        val nextCos = oscCos * dCos - oscSin * dSin
        oscSin = oscCos * dSin + oscSin * dCos
        oscCos = nextCos
        if ((++stepCount and 1023) == 0) {
            val inv = 1.0 / sqrt(oscCos * oscCos + oscSin * oscSin)
            oscCos *= inv
            oscSin *= inv
        }
        return out
    }

    private class Ap2(private val c: Double) {
        private var x1 = 0.0
        private var x2 = 0.0
        private var y1 = 0.0
        private var y2 = 0.0

        fun process(x: Double): Double {
            val y = c * (x + y2) - x2
            x2 = x1
            x1 = x
            y2 = y1
            y1 = y
            return y
        }
    }
}

private class SimpleRadix2Fft(private val size: Int) {
    private val reverse = IntArray(size) { Integer.reverse(it) ushr (32 - Integer.numberOfTrailingZeros(size)) }
    private val cosine = DoubleArray(size / 2) { cos(-2.0 * PI * it / size) }
    private val sine = DoubleArray(size / 2) { sin(-2.0 * PI * it / size) }

    fun transform(real: DoubleArray, imaginary: DoubleArray, inverse: Boolean) {
        for (i in 0 until size) {
            val j = reverse[i]
            if (i < j) {
                val r = real[i]; real[i] = real[j]; real[j] = r
                val im = imaginary[i]; imaginary[i] = imaginary[j]; imaginary[j] = im
            }
        }
        val sign = if (inverse) -1.0 else 1.0
        var length = 2
        while (length <= size) {
            val half = length / 2
            val step = size / length
            var start = 0
            while (start < size) {
                for (j in 0 until half) {
                    val a = start + j
                    val b = a + half
                    val index = j * step
                    val c = cosine[index]
                    val s = sign * sine[index]
                    val re = real[b] * c - imaginary[b] * s
                    val im = real[b] * s + imaginary[b] * c
                    real[b] = real[a] - re
                    imaginary[b] = imaginary[a] - im
                    real[a] += re
                    imaginary[a] += im
                }
                start += length
            }
            length *= 2
        }
        if (inverse) {
            val invSize = 1.0 / size
            for (i in 0 until size) {
                real[i] *= invSize
                imaginary[i] *= invSize
            }
        }
    }
}
