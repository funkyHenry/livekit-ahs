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

class RecentRiskWindowTest {
    @Test fun shortGapsPreserveEvidenceButDoNotCountAsHits() {
        val window = RecentRiskWindow(60, 36, 12)
        repeat(3) {
            repeat(12) { window.add(true) }
            if (it < 2) repeat(10) { window.add(false) }
        }
        assertTrue(window.qualified)
        window.add(false)
        assertFalse("Stale hits cannot trigger during a current miss", window.qualified)
        assertEquals(1.0, window.score, 0.0)
    }

    @Test fun longGapRequiresFreshEvidence() {
        val window = RecentRiskWindow(60, 36, 12)
        repeat(35) { window.add(true) }
        repeat(13) { window.add(false) }
        assertEquals(0.0, window.score, 0.0)
        repeat(35) { window.add(true) }
        assertFalse(window.qualified)
        window.add(true)
        assertTrue(window.qualified)
    }

    @Test fun sparsePeaksExpireOutsideTheRecentWindow() {
        val window = RecentRiskWindow(60, 36, 12)
        repeat(200) { i ->
            window.add(i % 10 < 3)
            assertFalse("Sparse peaks must not accumulate forever", window.qualified)
        }
        window.clear()
        assertEquals(0.0, window.score, 0.0)
        repeat(35) { window.add(true) }
        assertFalse(window.qualified)
    }
}
