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

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.round
import kotlin.math.sin
import kotlin.math.sqrt

/** Experimental single-channel feedback control. All mutable state belongs to one audio thread. */
class AhsCore(
    val sampleRate: Int,
    private val renderGuard: Boolean = false,
    private val frequencyShiftHz: Double = 0.0,
) {
    enum class State { NORMAL, SUSPECT, SUPPRESS, PROTECT, RECOVER }

    var state = State.NORMAL
        private set
    var sampleIndex = 0L
        private set
    var candidateHz = 0.0
        private set
    var confidence = 0.0
        private set
    var prominenceDb = 0.0
        private set
    var tonalFraction = 0.0
        private set
    var gain = 1.0
        private set
    val gainDb get() = 20.0 * log10(gain.coerceAtLeast(1e-9))
    val activeNotches get() = notches.count { it.wet > 0.001 }
    var riskScore = 0.0
        private set
    var candidateEvidenceMs = 0.0
        private set
    var protectionReason = "NONE"
        private set
    var clearMs = 0.0
        private set
    var reentryEvidenceMs = 0.0
        private set
    var dominantEvidenceMs = 0.0
        private set
    var frameInputDbfs = -180.0
        private set
    var frameFilteredDbfs = -180.0
        private set
    val targetGainDb get() = 20.0 * log10(targetGain)
    val protectionHoldRemainingMs get() = if (protecting) {
        (protectionHoldSamples - (sampleIndex - protectionStarted)).coerceAtLeast(0) * 1000.0 / sampleRate
    } else {
        0.0
    }

    private val hop = sampleRate / 100
    private val size = Integer.highestOneBit((sampleRate * 0.032).toInt() - 1) shl 1
    private val history = DoubleArray(size)
    private val filteredHistory = DoubleArray(size)
    private val window = DoubleArray(size) { 0.5 - 0.5 * cos(2.0 * PI * it / (size - 1)) }
    private val real = DoubleArray(size)
    private val imaginary = DoubleArray(size)
    private val power = DoubleArray(size / 2 + 1)
    private val filteredPower = DoubleArray(size / 2 + 1)
    private val spectralEnergyScale = 2.0 / (size * window.sumOf { it * it })
    private val fft = Radix2Fft(size)
    private val candidates = Array(4) { Candidate() }
    private val peakBins = IntArray(4)
    private val peakPowers = DoubleArray(4)
    private val notches = Array(4) { Notch(sampleRate) }

    // Dynamic 4th-order Butterworth LPF at 9 kHz on wideband capture (>=32 kHz):
    // stays transparent (wet=0) on speech/noise, and engages within ~40 ms when
    // >10 kHz narrowband ultrasonic feedback appears, keeping all 4 notch slots free.
    private val ultrasonicLpf = if (!renderGuard && sampleRate >= 32000) UltrasonicLpf(sampleRate, 9000.0) else null
    private val frequencyShifter = if (!renderGuard && abs(frequencyShiftHz) > 0.01) FrequencyShifter(sampleRate, frequencyShiftHz) else null
    private var ultrasonicEvidence = 0L
    private var ultrasonicLastSeen = Long.MIN_VALUE / 2
    private val gainAttack = 1.0 - exp(-1.0 / (sampleRate * 0.015))
    private val gainRelease = 1.0 - exp(-1.0 / (sampleRate * 1.5))
    private var writeIndex = 0
    private var untilAnalysis = hop

    // Acquisition stays strict. Only an existing candidate may use the weaker
    // continuation threshold, and gaps decay evidence instead of counting as hits.
    private val candidateGapSamples = sampleRate / 4L
    private val protectionHoldSamples = sampleRate * 3L
    private val clearSamplesRequired = sampleRate * 2L
    private val riskSamplesRequired = sampleRate * 9L / 10

    // One observation per 10 ms hop: 280/600 ms with <=200 ms gaps (tolerates
    // pulsing/mode-hopping whistles); severe risk uses 200/300 ms with <=60 ms gaps.
    private val protectionWindow = RecentRiskWindow(60, 28, 20)
    private val severeWindow = RecentRiskWindow(30, 20, 6)
    private val protectionStepSamples = sampleRate * 15L / 100
    private val reentrySamplesRequired = sampleRate * 3L / 10
    private val reliableEvidenceRequired = sampleRate * 2L / 5
    private val protectionStepsDb = doubleArrayOf(-6.0, -18.0)
    private var protectionStarted = 0L
    private var protecting = false
    private var clearSamples = 0L
    private var riskSamples = 0L
    private var protectionStep = 0
    private var escalationSamples = 0L
    private var riskFrequency = 0.0
    private var reentrySamples = 0L
    private var targetGain = 1.0
    private var inputEnergy = 0.0
    private var filteredEnergy = 0.0
    private var frameFilteredEnergy = 0.0
    private var frameFilteredSamples = 0

    init { require(sampleRate in setOf(16000, 32000, 48000)) }

    fun processSample(input: Float): Float {
        val x = input.toDouble()
        sampleIndex++
        var output = x
        if (!renderGuard) {
            if (ultrasonicLpf != null) output = ultrasonicLpf.process(output)
            for (notch in notches) output = notch.process(output)
        }
        history[writeIndex] = x
        filteredHistory[writeIndex] = output // Before overall gain; retain real filter transients.
        writeIndex = (writeIndex + 1) and (size - 1)
        filteredEnergy += output * output
        frameFilteredEnergy += output * output
        frameFilteredSamples++
        if (frameFilteredSamples >= hop) {
            frameFilteredDbfs = 10.0 * log10((frameFilteredEnergy / frameFilteredSamples).coerceAtLeast(1e-18))
            frameFilteredEnergy = 0.0
            frameFilteredSamples = 0
        }
        gain += (targetGain - gain) * if (targetGain < gain) gainAttack else gainRelease
        output *= gain
        if (frequencyShifter != null) output = frequencyShifter.process(output)
        inputEnergy += x * x
        if (--untilAnalysis == 0) {
            if (sampleIndex >= size) analyze()
            inputEnergy = 0.0
            filteredEnergy = 0.0
            untilAnalysis = hop
        }
        return output.coerceIn(-1.0, 1.0).toFloat()
    }

    fun notchFrequencies(): List<Double> = if (activeNotches == 0) emptyList() else notches.filter { it.wet > 0.001 }.map { it.frequency }
    fun notchDepths(): List<Double> = if (activeNotches == 0) emptyList() else notches.filter { it.wet > 0.001 }.map { it.depthDb }

    private fun analyze() {
        var total = 1e-20
        var filteredTotal = 1e-20
        if (!renderGuard) {
            // Pack two real signals (input -> real, post-notch -> imaginary) into one complex FFT.
            for (i in 0 until size) {
                val idx = (writeIndex + i) and (size - 1)
                val w = window[i]
                real[i] = history[idx] * w
                imaginary[i] = filteredHistory[idx] * w
            }
            fft.transform(real, imaginary)
            val half = size / 2
            power[0] = real[0] * real[0]
            filteredPower[0] = imaginary[0] * imaginary[0]
            power[half] = real[half] * real[half]
            filteredPower[half] = imaginary[half] * imaginary[half]
            for (k in 1 until half) {
                val m = size - k
                val rk = real[k]
                val ik = imaginary[k]
                val rm = real[m]
                val im = imaginary[m]
                val xr = 0.5 * (rk + rm)
                val xi = 0.5 * (ik - im)
                val yr = 0.5 * (ik + im)
                val yi = 0.5 * (rm - rk)
                val p = xr * xr + xi * xi
                val fp = yr * yr + yi * yi
                power[k] = p
                filteredPower[k] = fp
                total += p
                filteredTotal += fp
            }
        } else {
            for (i in 0 until size) {
                real[i] = history[(writeIndex + i) and (size - 1)] * window[i]
                imaginary[i] = 0.0
            }
            fft.transform(real, imaginary)
            for (i in power.indices) {
                val p = real[i] * real[i] + imaginary[i] * imaginary[i]
                power[i] = p
                filteredPower[i] = p
                if (i > 0 && i < power.lastIndex) total += p
            }
            filteredTotal = total
        }
        peakBins.fill(0)
        peakPowers.fill(0.0)
        // Start above low-frequency rumble; cover upper-band feedback up to 18 kHz within Nyquist margin.
        val first = maxOf(3, (250.0 * size / sampleRate).toInt())
        val last = minOf(power.lastIndex - 8, (18000.0 * size / sampleRate).toInt())
        for (bin in first..last) {
            val value = power[bin]
            if (value < power[bin - 1] || value <= power[bin + 1]) continue
            for (slot in peakBins.indices) {
                if (value > peakPowers[slot]) {
                    for (j in peakBins.lastIndex downTo slot + 1) {
                        peakBins[j] = peakBins[j - 1]
                        peakPowers[j] = peakPowers[j - 1]
                    }
                    peakBins[slot] = bin
                    peakPowers[slot] = value
                    break
                }
            }
        }
        val audible = inputEnergy / hop > 10.0.pow(-55.0 / 10.0)
        frameInputDbfs = 10.0 * log10((inputEnergy / hop).coerceAtLeast(1e-18))
        frameFilteredDbfs = 10.0 * log10((filteredEnergy / hop).coerceAtLeast(1e-18))
        var strongCount = 0
        var lowestBin = size
        for (bin in peakBins) {
            if (bin > 0 && (power[bin - 1] + power[bin] + power[bin + 1]) / total > 0.10) {
                strongCount++
                lowestBin = minOf(lowestBin, bin)
            }
        }
        var harmonicStack = strongCount >= 3 && lowestBin.toDouble() * sampleRate / size < 800.0
        if (harmonicStack) {
            for (bin in peakBins) {
                if (bin <= 0 || (power[bin - 1] + power[bin] + power[bin + 1]) / total <= 0.10) continue
                val ratio = bin.toDouble() / lowestBin
                // Allow FFT-bin quantization when comparing harmonic spacing.
                if (abs(bin - lowestBin * round(ratio)) > 1.5) harmonicStack = false
            }
            val strongest = peakBins[0]
            harmonicStack = harmonicStack && (power[strongest - 1] + power[strongest] + power[strongest + 1]) / total < 0.45
        }
        var anyCandidate = false
        var confirmed = false
        var ultrasonicHit = false
        var reliableTone = false
        var dominantTone = false
        var rapidTone = false
        var dominantResidualTone = false
        var residualTone = false
        var severeTone = false
        var audibleAfterGain = false
        var residualFrequency = 0.0
        var largestResidualBand = 0.0
        confidence = 0.0
        candidateHz = 0.0
        prominenceDb = 0.0
        tonalFraction = 0.0
        candidateEvidenceMs = 0.0
        dominantEvidenceMs = 0.0
        for (candidate in candidates) {
            if (sampleIndex - candidate.lastSeen > candidateGapSamples) candidate.clear()
        }
        for (slot in peakBins.indices) {
            val bin = peakBins[slot]
            if (bin == 0) continue
            val fraction = (power[bin - 1] + power[bin] + power[bin + 1]) / total
            var neighbors = 1e-20
            var neighborCount = 0
            for (offset in -8..8) {
                if (abs(offset) <= 2 || bin + offset !in power.indices) continue
                neighbors += power[bin + offset]
                neighborCount++
            }
            val prominence = 10.0 * log10(power[bin] / (neighbors / neighborCount))
            val inputBand = power[bin - 1] + power[bin] + power[bin + 1]
            val residualBand = filteredPower[bin - 1] + filteredPower[bin] + filteredPower[bin + 1]
            var residualNeighbors = 1e-20
            for (offset in -8..8) {
                if (abs(offset) > 2 && bin + offset in filteredPower.indices) residualNeighbors += filteredPower[bin + offset]
            }
            val residualFraction = residualBand / filteredTotal
            val residualProminence = 10.0 * log10(filteredPower[bin].coerceAtLeast(1e-20) / (residualNeighbors / neighborCount))
            val residualBandEnergy = residualBand * spectralEnergyScale
            val bandRisk = residualBandEnergy > 10.0.pow(-43.0 / 10.0) &&
                residualBand / inputBand.coerceAtLeast(1e-20) > 0.25 &&
                residualFraction >= 0.30 && residualProminence >= 9.0
            if (slot == 0) {
                candidateHz = bin.toDouble() * sampleRate / size
                prominenceDb = prominence
                tonalFraction = fraction
            }
            if (!audible || harmonicStack) continue
            val strong = fraction >= 0.16 && prominence >= 9.0
            // Speech formants can pass the acquisition threshold for a few
            // frames. Whole-stream gain needs a more dominant, persistent peak.
            val dominant = fraction >= 0.45 && prominence >= 12.0
            if (dominant) dominantTone = true
            if (dominant && bandRisk) dominantResidualTone = true
            if (dominant && bandRisk && residualBandEnergy * gain * gain > 10.0.pow(-35.0 / 10.0)) audibleAfterGain = true
            if (fraction < 0.10 || prominence < 6.0) continue
            val left = log10(power[bin - 1].coerceAtLeast(1e-20))
            val center = log10(power[bin].coerceAtLeast(1e-20))
            val right = log10(power[bin + 1].coerceAtLeast(1e-20))
            val denominator = left - 2.0 * center + right
            val offset = if (abs(denominator) > 1e-12) (0.5 * (left - right) / denominator).coerceIn(-0.5, 0.5) else 0.0
            val frequency = (bin + offset) * sampleRate / size
            val tolerance = sampleRate.toDouble() / size * 2.0
            val trackingTolerance = maxOf(tolerance, minOf(180.0, maxOf(120.0, frequency * 0.04)))
            var existing: Candidate? = null
            var nearest = trackingTolerance
            for (track in candidates) {
                val distance = abs(track.frequency - frequency)
                if (track.lastSeen != sampleIndex && sampleIndex - track.lastSeen <= candidateGapSamples && distance < nearest) {
                    existing = track
                    nearest = distance
                }
            }
            if (!strong && existing == null) continue
            val candidate = existing ?: candidates.minWith(compareBy<Candidate> { it.confirmed }.thenBy { it.lastSeen }).also {
                it.clear()
                it.initialDb = 10.0 * log10(power[bin].coerceAtLeast(1e-20))
            }
            if (candidate.lastSeen == sampleIndex) continue
            anyCandidate = true
            candidate.frequency = frequency
            candidate.lastSeen = sampleIndex
            candidate.evidence = minOf(candidate.evidence + hop, sampleRate.toLong())
            if (strong) candidate.strongEvidence = minOf(candidate.strongEvidence + hop, sampleRate.toLong())
            candidate.reliableEvidence = if (dominant) {
                minOf(candidate.reliableEvidence + hop, sampleRate.toLong())
            } else {
                (candidate.reliableEvidence - hop).coerceAtLeast(0)
            }
            dominantEvidenceMs = maxOf(dominantEvidenceMs, candidate.reliableEvidence * 1000.0 / sampleRate)
            if (dominant && candidate.reliableEvidence >= reliableEvidenceRequired) reliableTone = true
            val durationMs = candidate.evidence * 1000.0 / sampleRate
            val growth = 10.0 * log10(power[bin].coerceAtLeast(1e-20)) - candidate.initialDb
            // Stable pure tones remain intrinsically ambiguous; log them for false-positive review.
            val requiredMs = if (growth >= 3.0) 100.0 else 500.0
            val requiredStrongSamples = sampleRate * (if (growth >= 3.0) 0.10 else 0.12)
            // Weak continuation alone must not turn a single short tone into a
            // confirmed event. Latch confirmation until the track expires.
            if (durationMs >= requiredMs && candidate.strongEvidence >= requiredStrongSamples) candidate.confirmed = true
            val score = if (candidate.confirmed) 1.0 else minOf(durationMs / requiredMs, candidate.strongEvidence / requiredStrongSamples).coerceIn(0.0, 0.99)
            if (frequency >= 10000.0 && strong) ultrasonicHit = true
            if (score >= confidence) {
                confidence = score
                candidateHz = frequency
                prominenceDb = prominence
                tonalFraction = fraction
                candidateEvidenceMs = durationMs
            }
            if (!candidate.confirmed && protectionWindow.score > 0.0 && frequency >= 1500.0 && dominant && bandRisk) {
                // Once confirmed upper-band risk is already active, mode hopping to a
                // new dominant peak bridges the rolling window instead of creating a gap.
                rapidTone = true
                if (residualBand > largestResidualBand) {
                    largestResidualBand = residualBand
                    residualFrequency = frequency
                }
            }
            if (candidate.confirmed) {
                confirmed = true
                // Short-window protection for confirmed upper-band feedback,
                // while retaining harmonic rejection and residual gating.
                if ((dominant || frequency >= 1500.0 && fraction >= 0.30 && prominence >= 9.0) && bandRisk) {
                    residualTone = true
                    if (frequency >= 1500.0) rapidTone = true
                    if (residualBand > largestResidualBand) {
                        largestResidualBand = residualBand
                        residualFrequency = frequency
                    }
                    if (residualBandEnergy * gain * gain > 10.0.pow(-35.0 / 10.0)) audibleAfterGain = true
                    if (frequency >= 1500.0 && residualFraction >= 0.60 && residualProminence >= 15.0 &&
                        residualBandEnergy > 10.0.pow(-25.0 / 10.0)) {
                        severeTone = true
                    }
                }
                if (!renderGuard) {
                    if (frequency < 10000.0 || ultrasonicLpf == null) updateNotch(frequency)
                }
            }
        }
        if (ultrasonicLpf != null) {
            if (ultrasonicHit) {
                ultrasonicEvidence = minOf(ultrasonicEvidence + hop, sampleRate.toLong())
                ultrasonicLastSeen = sampleIndex
                if (ultrasonicEvidence >= hop * 3) ultrasonicLpf.engage()
            } else {
                ultrasonicEvidence = (ultrasonicEvidence - hop).coerceAtLeast(0)
                if (sampleIndex - ultrasonicLastSeen > sampleRate * 3L) ultrasonicLpf.release()
            }
        }
        for (candidate in candidates) {
            if (candidate.lastSeen != sampleIndex) {
                candidate.evidence = (candidate.evidence - hop / 2).coerceAtLeast(0)
                candidate.strongEvidence = (candidate.strongEvidence - hop / 2).coerceAtLeast(0)
                candidate.reliableEvidence = (candidate.reliableEvidence - hop).coerceAtLeast(0)
            }
        }
        // Preserve the conservative 900 ms path for dominant residual peaks.
        // Confirmed upper-band peaks also use a recent window: mode hopping between
        // confirmed upper-band resonances retains evidence rather than resetting.
        riskSamples = if (dominantResidualTone) {
            minOf(riskSamples + hop, riskSamplesRequired)
        } else {
            (riskSamples - hop * 2).coerceAtLeast(0)
        }
        if (residualFrequency > 0.0) {
            if (riskFrequency > 0.0 && (residualFrequency < 1500.0 || riskFrequency < 1500.0) &&
                abs(residualFrequency - riskFrequency) > 180.0) {
                protectionWindow.clear()
                severeWindow.clear()
            }
            riskFrequency = residualFrequency
        }
        protectionWindow.add(rapidTone)
        severeWindow.add(severeTone)
        val rollingRiskScore = protectionWindow.score
        val rollingRiskQualified = protectionWindow.qualified
        riskScore = maxOf(riskSamples.toDouble() / riskSamplesRequired, rollingRiskScore, severeWindow.score)
        val recovering = !protecting && gain < 0.99
        reentrySamples = if (recovering && reliableTone && residualTone) {
            minOf(reentrySamples + hop, reentrySamplesRequired)
        } else {
            (reentrySamples - hop * 2).coerceAtLeast(0)
        }
        reentryEvidenceMs = reentrySamples * 1000.0 / sampleRate
        val trigger = when {
            recovering && reentrySamples >= reentrySamplesRequired -> "SUSTAINED_RECOVERY_RISK"
            recovering -> null // No shortcut around the fresh reentry evidence requirement.
            severeWindow.qualified -> "SEVERE_NARROWBAND"
            rollingRiskQualified -> "PERSISTENT_RESIDUAL"
            riskSamples >= riskSamplesRequired && dominantResidualTone -> "PERSISTENT_RESIDUAL"
            else -> null
        }
        if (trigger != null && !protecting) {
            protecting = true
            protectionStarted = sampleIndex
            protectionReason = trigger
            clearSamples = 0
            protectionStep = if (severeWindow.qualified) protectionStepsDb.lastIndex else 0
            escalationSamples = 0
        }
        if (protecting) {
            // Require NEW evidence after the light gain has settled. If -6 dB
            // already makes the residual quiet, elapsed time alone cannot escalate.
            escalationSamples = if (sampleIndex - protectionStarted >= sampleRate / 20 && (residualTone || dominantResidualTone) && audibleAfterGain) {
                minOf(escalationSamples + hop, protectionStepSamples)
            } else {
                (escalationSamples - hop).coerceAtLeast(0)
            }
            if (protectionStep < protectionStepsDb.lastIndex && (severeWindow.qualified || escalationSamples >= protectionStepSamples)) {
                protectionStep++
                escalationSamples = 0
                protectionReason = "PERSISTENT_AFTER_LIGHT"
            }
            // A short or weak peak can spend clearance credit, but cannot erase
            // it in one frame. Only sustained, dominant evidence blocks release.
            clearSamples = when {
                protectionWindow.qualified || severeWindow.qualified || reliableTone -> (clearSamples - hop * 2).coerceAtLeast(0)
                dominantTone -> (clearSamples - hop).coerceAtLeast(0)
                else -> minOf(clearSamples + hop, clearSamplesRequired)
            }
            if (sampleIndex - protectionStarted >= protectionHoldSamples && clearSamples >= clearSamplesRequired) {
                protecting = false
                protectionReason = "RISK_CLEARED"
                reentrySamples = 0
                protectionStep = 0
                protectionWindow.clear()
                severeWindow.clear()
            }
        }
        clearMs = clearSamples * 1000.0 / sampleRate
        targetGain = if (protecting) 10.0.pow(protectionStepsDb[protectionStep] / 20.0) else 1.0
        for (notch in notches) {
            if (sampleIndex - notch.lastSeen > sampleRate * 3L) notch.release()
        }
        state = when {
            targetGain < 0.99 -> State.PROTECT
            confirmed || notches.any { it.targetWet > 0.0 } -> State.SUPPRESS
            activeNotches > 0 || gain < 0.99 -> State.RECOVER
            anyCandidate -> State.SUSPECT
            else -> State.NORMAL
        }
    }

    private fun updateNotch(frequency: Double) {
        val binTolerance = sampleRate.toDouble() / size * 2.0
        val existing = notches.firstOrNull {
            it.wet > 0.001 && abs(it.frequency - frequency) < maxOf(binTolerance, it.bandwidth * 0.65)
        }
        val notch = existing
            ?: notches.firstOrNull { it.wet < 0.001 && it.targetWet == 0.0 }
            ?: notches.minByOrNull { it.lastSeen }?.takeIf { sampleIndex - it.lastSeen > sampleRate / 2 }
            ?: return
        if (existing == null) notch.configure(frequency) else notch.retarget(frequency)
        notch.lastSeen = sampleIndex
        if (sampleIndex - notch.lastDeepened >= hop * 8 || notch.depthDb == 0.0) {
            notch.depthDb = (notch.depthDb + 3.0).coerceIn(6.0, 24.0)
            notch.targetWet = 1.0 - 10.0.pow(-notch.depthDb / 20.0)
            notch.lastDeepened = sampleIndex
        }
    }

    private class Candidate {
        var frequency = 0.0
        var lastSeen = Long.MIN_VALUE / 2
        var initialDb = 0.0
        var evidence = 0L
        var strongEvidence = 0L
        var reliableEvidence = 0L
        var confirmed = false

        fun clear() {
            lastSeen = Long.MIN_VALUE / 2
            evidence = 0
            strongEvidence = 0
            reliableEvidence = 0
            confirmed = false
        }
    }

    private class Notch(private val rate: Int) {
        var frequency = 0.0
        var bandwidth = 0.0
        var wet = 0.0
        var targetWet = 0.0
        var depthDb = 0.0
        var lastSeen = Long.MIN_VALUE / 2
        var lastDeepened = Long.MIN_VALUE / 2
        private var b0 = 1.0
        private var b1 = 0.0
        private var b2 = 0.0
        private var a1 = 0.0
        private var a2 = 0.0
        private var z1 = 0.0
        private var z2 = 0.0
        private val attack = 1.0 - exp(-1.0 / (rate * 0.01))
        private val release = 1.0 - exp(-1.0 / (rate * 1.0))

        fun configure(hz: Double) {
            frequency = hz
            coefficients()
            z1 = 0.0
            z2 = 0.0
            wet = 0.0
            depthDb = 0.0
        }

        private fun coefficients() {
            bandwidth = maxOf(60.0, frequency / 30.0)
            val omega = 2.0 * PI * frequency / rate
            val alpha = sin(omega) / (2.0 * frequency / bandwidth)
            val a0 = 1.0 + alpha
            b0 = 1.0 / a0
            b1 = -2.0 * cos(omega) / a0
            b2 = b0
            a1 = b1
            a2 = (1.0 - alpha) / a0
        }

        fun retarget(hz: Double) {
            // Follow drift briskly without resetting the IIR history or depth.
            frequency += (hz - frequency) * 0.35
            coefficients()
        }

        fun release() { targetWet = 0.0 }

        fun process(x: Double): Double {
            wet += (targetWet - wet) * if (targetWet > wet) attack else release
            if (wet < 1e-6 && targetWet == 0.0) { wet = 0.0; return x }
            val filtered = b0 * x + z1
            z1 = b1 * x - a1 * filtered + z2
            z2 = b2 * x - a2 * filtered
            return x + wet * (filtered - x)
        }
    }
}

/** Bounded evidence window: gaps are misses, and long gaps expire all earlier hits. */
class RecentRiskWindow(private val frames: Int, private val requiredHits: Int, private val maxGap: Int) {
    private val hits = BooleanArray(frames)
    private var index = 0
    private var count = 0
    private var gap = 0
    private var currentHit = false
    val score get() = (count.toDouble() / requiredHits).coerceIn(0.0, 1.0)
    val qualified get() = currentHit && count >= requiredHits

    fun add(hit: Boolean) {
        gap = if (hit) 0 else gap + 1
        if (gap > maxGap) {
            clear()
            return
        }
        if (hits[index]) count--
        hits[index] = hit
        if (hit) count++
        index = (index + 1) % frames
        currentHit = hit
    }

    fun clear() {
        hits.fill(false)
        index = 0
        count = 0
        gap = 0
        currentHit = false
    }
}

/** Iterative FFT with tables allocated once at initialization. */
private class Radix2Fft(private val size: Int) {
    private val reverse = IntArray(size) { Integer.reverse(it) ushr (32 - Integer.numberOfTrailingZeros(size)) }
    private val cosine = DoubleArray(size / 2) { cos(-2.0 * PI * it / size) }
    private val sine = DoubleArray(size / 2) { sin(-2.0 * PI * it / size) }

    fun transform(real: DoubleArray, imaginary: DoubleArray) {
        for (i in 0 until size) {
            val j = reverse[i]
            if (i < j) {
                val r = real[i]; real[i] = real[j]; real[j] = r
                val im = imaginary[i]; imaginary[i] = imaginary[j]; imaginary[j] = im
            }
        }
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
                    val re = real[b] * cosine[index] - imaginary[b] * sine[index]
                    val im = real[b] * sine[index] + imaginary[b] * cosine[index]
                    real[b] = real[a] - re
                    imaginary[b] = imaginary[a] - im
                    real[a] += re
                    imaginary[a] += im
                }
                start += length
            }
            length *= 2
        }
    }
}

/** Dynamic 4th-order Butterworth low-pass (2 cascaded biquads) to suppress ultrasonic feedback above 9 kHz. */
private class UltrasonicLpf(rate: Int, cutoffHz: Double) {
    private val stage1 = BiquadLpf(rate, cutoffHz, 0.54119610)
    private val stage2 = BiquadLpf(rate, cutoffHz, 1.30656296)
    private val attack = 1.0 - exp(-1.0 / (rate * 0.01))
    private val release = 1.0 - exp(-1.0 / (rate * 1.0))
    private var wet = 0.0
    private var targetWet = 0.0

    fun engage() { targetWet = 1.0 }
    fun release() { targetWet = 0.0 }

    fun process(x: Double): Double {
        wet += (targetWet - wet) * if (targetWet > wet) attack else release
        if (wet < 1e-6 && targetWet == 0.0) {
            wet = 0.0
            return x
        }
        val filtered = stage2.process(stage1.process(x))
        return x + wet * (filtered - x)
    }

    private class BiquadLpf(rate: Int, cutoffHz: Double, q: Double) {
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

/**
 * Single-sideband (SSB) frequency shifter using Olli Niemitalo's 4+4 all-pass Hilbert
 * phase-difference network (~90 deg +/- 0.7 deg across 100 Hz - 20 kHz at 48 kHz)
 * and a coupled quadrature oscillator. Breaks fixed-frequency acoustic feedback loops.
 */
private class FrequencyShifter(sampleRate: Int, shiftHz: Double) {
    private val pathA = arrayOf(
        AllPass2(0.47940086558884),
        AllPass2(0.87621849353931),
        AllPass2(0.976597589508199),
        AllPass2(0.997499255935549),
    )
    private val pathB = arrayOf(
        AllPass2(0.161758498367701),
        AllPass2(0.733028932341491),
        AllPass2(0.945349700329113),
        AllPass2(0.990599156684529),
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

    private class AllPass2(private val c: Double) {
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
