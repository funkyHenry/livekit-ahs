# LiveKit AHS module (v2.2.2) consumer ProGuard / R8 rules
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**
-keep public class com.funkyhenry.livekit.ahs.** { *; }
