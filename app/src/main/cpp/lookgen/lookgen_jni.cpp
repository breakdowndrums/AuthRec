// JNI for com.authrec.lookgen.Llm (see lookgen_llm.h).
#include <jni.h>

#include "lookgen_llm.h"

using lookgen::Llm;
using lookgen::Progress;

static std::string str(JNIEnv* env, jstring s) {
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out(c);
    env->ReleaseStringUTFChars(s, c);
    return out;
}

static void fail(JNIEnv* env, const std::string& msg) {
    env->ThrowNew(env->FindClass("java/io/IOException"), msg.c_str());
}

extern "C" {

JNIEXPORT jlong JNICALL Java_com_authrec_lookgen_Llm_nativeLoad(JNIEnv* env, jclass, jstring path, jstring prefix,
                                                                 jint threads, jint ctx, jstring state, jlong progress) {
    std::string error;
    Llm* llm = Llm::load(str(env, path), str(env, prefix), threads, ctx, str(env, state),
                         reinterpret_cast<Progress*>(progress), error);
    if (!llm) fail(env, error);
    return reinterpret_cast<jlong>(llm);
}

static std::vector<std::string> strs(JNIEnv* env, jobjectArray a) {
    std::vector<std::string> out;
    for (jsize i = 0, n = a ? env->GetArrayLength(a) : 0; i < n; ++i) {
        auto s = (jstring)env->GetObjectArrayElement(a, i);
        out.push_back(str(env, s));
        env->DeleteLocalRef(s);
    }
    return out;
}

JNIEXPORT jstring JNICALL Java_com_authrec_lookgen_Llm_nativeGenerate(JNIEnv* env, jclass, jlong h, jstring prompt,
                                                                      jstring grammar, jobjectArray keys,
                                                                      jobjectArray entryKeys, jint maxTokens,
                                                                      jfloat temp, jint seed, jlong progress) {
    std::string error;
    std::string out = reinterpret_cast<Llm*>(h)->generate(str(env, prompt), str(env, grammar), strs(env, keys),
                                                          strs(env, entryKeys), maxTokens, temp, (uint32_t)seed,
                                                          reinterpret_cast<Progress*>(progress), error);
    if (!error.empty()) { fail(env, error); return nullptr; }
    return env->NewStringUTF(out.c_str());
}

// Progress: made by the caller, read from any thread while a load or request runs.
JNIEXPORT jlong JNICALL Java_com_authrec_lookgen_Llm_nativeProgressNew(JNIEnv*, jclass) {
    return reinterpret_cast<jlong>(new Progress());
}

JNIEXPORT void JNICALL Java_com_authrec_lookgen_Llm_nativeProgressFree(JNIEnv*, jclass, jlong p) {
    delete reinterpret_cast<Progress*>(p);
}

JNIEXPORT void JNICALL Java_com_authrec_lookgen_Llm_nativeProgressCancel(JNIEnv*, jclass, jlong p) {
    reinterpret_cast<Progress*>(p)->cancel = true;
}

// {stage, done, total, fromState}
JNIEXPORT jintArray JNICALL Java_com_authrec_lookgen_Llm_nativeProgressRead(JNIEnv* env, jclass, jlong p) {
    auto* pr = reinterpret_cast<Progress*>(p);
    jint v[] = {pr->stage.load(), pr->done.load(), pr->total.load(), pr->fromState ? 1 : 0};
    jintArray a = env->NewIntArray(4);
    env->SetIntArrayRegion(a, 0, 4, v);
    return a;
}

JNIEXPORT jstring JNICALL Java_com_authrec_lookgen_Llm_nativeProgressText(JNIEnv* env, jclass, jlong p) {
    return env->NewStringUTF(reinterpret_cast<Progress*>(p)->getText().c_str());
}

JNIEXPORT jlongArray JNICALL Java_com_authrec_lookgen_Llm_nativeStats(JNIEnv* env, jclass, jlong h) {
    const auto& s = reinterpret_cast<Llm*>(h)->stats;
    jlong v[] = {s.loadMs, s.prefixTokens, s.prefixMs, s.promptTokens, s.promptMs, s.genTokens, s.genMs,
                 s.forcedTokens, s.steps};
    jlongArray a = env->NewLongArray(9);
    env->SetLongArrayRegion(a, 0, 9, v);
    return a;
}

JNIEXPORT void JNICALL Java_com_authrec_lookgen_Llm_nativeFree(JNIEnv*, jclass, jlong h) {
    delete reinterpret_cast<Llm*>(h);
}

}
