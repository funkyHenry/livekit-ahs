# livekit-ahs (`v2.2.2`)

面向 Android LiveKit 语音通话的**端侧近场啸叫抑制（Neural AHS）与跨设备回声门控**独立 Android Library 模块（包名：`com.funkyhenry.livekit.ahs`）。

## 核心特性（v2.2.2）

- **端侧流式 Neural AHS v2.1**：内置 `183.7 KB` FP32 ONNX 严格因果流式模型（`assets/neural_ahs_v2.onnx`，256 点精确 COLA STFT，算法延迟仅 `6 ms`），自动随 AAR 打包，宿主工程无需手动拷贝模型。
- **采集侧 +4 Hz 单边带移频**：Olli Niemitalo 4+4 全通希尔伯特网络，破坏声学闭环同相叠加条件；支持运行时热切换回规则 DSP v9（18 kHz 宽频陷波 + 动态 9 kHz 低通）。
- **无感跨机回声门控（LiveKit DataChannel）**：每 `40 ms` 通过 `LOSSY` DataChannel 发送 `5` 字节包络（`125 B/s`），无探测音、无蓝牙/定位权限；**保留同房第 1 遍正常外放**，在采集侧平滑压低 `-24 dB` 掐断第 2 遍起的循环回声，支持双讲直通与本地 AEC 防误解除。
- **实机性能验证（双 Hytera PDC680 / 骁龙 625 Cortex-A53）**：12 档连续 3.5 分钟通话 0 丢帧、0 尖锐啸叫、0 误解除，采集 P50 耗时 `2.94 – 2.98 ms`（P99 `< 5.0 ms`），播放侧 `PROTECT = 0`。

---

## 一、引入方式

### 方式 1：通过 JitPack 直接依赖（推荐）

1. 在 `settings.gradle` 中添加 JitPack 仓库：

```groovy
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
        maven { url 'https://jitpack.io' }
    }
}
```

2. 在 App 模块 `build.gradle` 中添加依赖：

```groovy
dependencies {
    implementation 'io.livekit:livekit-android:2.22.0'
    implementation 'com.github.funkyHenry:livekit-ahs:2.2.2'
}
```

### 方式 2：作为 Git Submodule / 本地 Module 引入

```bash
git submodule add https://github.com/funkyHenry/livekit-ahs.git third_party/livekit-ahs
```

在 `settings.gradle` 中加入：

```groovy
include ':livekit-ahs'
project(':livekit-ahs').projectDir = new File(rootDir, 'third_party/livekit-ahs/livekit-ahs')
```

在 App 模块 `build.gradle` 中添加：

```groovy
dependencies {
    implementation project(':livekit-ahs')
}
```

### 方式 3：自行编译 Release AAR

```bash
./gradlew :livekit-ahs:assembleRelease
```

产物位于 `livekit-ahs/build/outputs/aar/livekit-ahs-release.aar`（约 `265 KB`，已内置模型与 `consumer-rules.pro` 混淆规则）。

---

## 二、5 行代码接入

```kotlin
import com.funkyhenry.livekit.ahs.AhsConfig
import com.funkyhenry.livekit.ahs.AhsEngine
import io.livekit.android.LiveKit
import io.livekit.android.LiveKitOverrides
import io.livekit.android.room.track.LocalAudioTrackOptions

// 1. 创建 AHS 引擎（自动加载内置 neural_ahs_v2.onnx，默认启用 v2.2.2 全套能力）
val ahs = AhsEngine.create(
    context = applicationContext,
    config = AhsConfig(),
    onNearFieldEvent = { event ->
        // 可选：监听近场识别/解除事件
    },
)

// 2. 创建 LiveKit Room 时注入音频处理器
val room = LiveKit.create(
    appContext = applicationContext,
    overrides = LiveKitOverrides(audioOptions = ahs.audioOptions()),
)

// 3. 绑定 Room（自动通过 DataChannel 运行跨机近场回声门控）
ahs.attach(room, lifecycleScope, localIdentity = myUserId)

// 4. 连接房间并发布麦克风（强烈建议关闭 AGC，避免放大回声与底噪）
room.connect(wsUrl, token)
val mic = room.localParticipant.createAudioTrack(
    name = "mic",
    options = LocalAudioTrackOptions(autoGainControl = false),
)
room.localParticipant.publishAudioTrack(mic)

// 5. 断开或页面销毁时释放 ONNX 原生资源
ahs.release()
```

### 运行时动态开关

```kotlin
ahs.setNeuralAhsEnabled(true)         // true=Neural AHS v2.1；false=规则 DSP v9
ahs.setFrequencyShiftHz(4.0)          // +4 Hz 移频；0.0 关闭
ahs.setNearFieldEchoGateEnabled(true) // 近场跨机回声门控开关
ahs.setRenderGuardEnabled(true)       // 播放侧安全兜底开关
val statusText = ahs.nearFieldSummary()
```

---

## 三、本地测试

```bash
./gradlew :livekit-ahs:testDebugUnitTest :livekit-ahs:assembleRelease
```
