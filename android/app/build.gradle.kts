plugins {
  alias(libs.plugins.android.application)
  alias(libs.plugins.compose.compiler)
}

android {
  namespace = "com.lcmrl.colmapslam"
  compileSdk = 37
  defaultConfig {
    applicationId = "com.lcmrl.colmapslam"
    minSdk = 24
    targetSdk = 37
    versionCode = 1
    versionName = "1.0"

    ndk {
      // arm64-v8a: real devices, x86_64: emulator
      abiFilters += listOf("arm64-v8a", "x86_64")
    }
    externalNativeBuild {
      cmake {
        // libopencv_java4.so from the OpenCV AAR needs the shared C++ runtime
        arguments += listOf("-DANDROID_STL=c++_shared")
      }
    }
  }

  externalNativeBuild {
    cmake {
      path = file("src/main/cpp/CMakeLists.txt")
      version = "3.22.1"
    }
  }

  buildTypes {
    release {
      isMinifyEnabled = false
      proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
    }
  }
  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }
  buildFeatures {
    compose = true
    prefab = true // OpenCV C++ headers and libopencv_java4.so
  }
}

kotlin {
  jvmToolchain(17)
}

dependencies {
  implementation(platform(libs.androidx.compose.bom))
  implementation(libs.androidx.core.ktx)
  implementation(libs.androidx.activity.compose)
  implementation(libs.androidx.compose.ui)
  implementation(libs.androidx.compose.material3)
  implementation(libs.opencv)
  implementation(libs.onnxruntime.android) // ALIKED feature extractor (ONNX model)
}
