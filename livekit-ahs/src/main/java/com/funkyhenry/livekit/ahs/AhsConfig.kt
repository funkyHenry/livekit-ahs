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

/**
 * Configuration for [AhsEngine] (v2.2.2).
 *
 * Recommended LiveKit microphone options when using AHS:
 * `LocalAudioTrackOptions(autoGainControl = false, echoCancellation = true, noiseSuppression = true)`
 */
data class AhsConfig(
    /** Enable capture-side Acoustic Howling Suppression (AHS). */
    val enableCaptureAhs: Boolean = true,
    /** Use the bundled ONNX Neural AHS v2.1 model (183.7 KB, ~3 ms P50 on Cortex-A53). Falls back to rule-based v9 when false. */
    val enableNeuralAhs: Boolean = true,
    /** Capture-side SSB frequency shift in Hz (+4.0 Hz breaks phase-locked howling loops; set 0.0 to disable). */
    val frequencyShiftHz: Double = 4.0,
    /** Enable render-side safety guard against sustained narrowband howling. */
    val enableRenderGuard: Boolean = true,
    /** Enable passive LiveKit DataChannel cross-device near-field echo gate (preserves 1st-pass playback, ducks echo loops -24 dB). */
    val enableNearFieldEchoGate: Boolean = true,
    /** Asset path of the bundled ONNX model inside the AAR/APK. */
    val modelAssetPath: String = DEFAULT_MODEL_ASSET,
) {
    companion object {
        const val VERSION = "2.2.2"
        const val DEFAULT_MODEL_ASSET = "neural_ahs_v2.onnx"
    }
}

/**
 * Real-time telemetry emitted once per 10 ms audio frame by [LiveKitAhsAudioProcessor].
 */
data class AhsFrameMetrics(
    val direction: String,
    val state: String,
    val inputDbfs: Double,
    val outputDbfs: Double,
    val gainDb: Double,
    val processingUs: Long,
    val sampleRate: Int,
)

/**
 * Near-field peer state notification emitted by [AhsEngine].
 */
data class NearFieldPeerEvent(
    val peerIdentity: String,
    val isNearField: Boolean,
    val correlationScore: Double,
    val reason: String,
)
