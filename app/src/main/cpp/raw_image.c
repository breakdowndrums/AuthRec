// The camera's RAW buffers as GL textures, without a copy (gl/RawBuffers.kt), and the encoder's
// buffers made ahead (record/Recorder.kt). Only this much is native: Java can't make an EGL image
// of a HardwareBuffer, nor ask a Surface for its buffers.
#include <jni.h>
#include <android/hardware_buffer.h>
#include <android/hardware_buffer_jni.h>
#include <android/native_window_jni.h>
#define EGL_EGLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#define GL_GLEXT_PROTOTYPES
#include <GLES2/gl2ext.h>

#define JNI(type, name) JNIEXPORT type JNICALL Java_com_authrec_gl_RawBuffers_##name

/** An EGL image of [buffer] (it keeps the buffer's memory alive), or 0 if the driver won't make one. */
JNI(jlong, imageOf)(JNIEnv *env, jobject self, jobject buffer) {
    PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC client = (PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC) eglGetProcAddress("eglGetNativeClientBufferANDROID");
    PFNEGLCREATEIMAGEKHRPROC create = (PFNEGLCREATEIMAGEKHRPROC) eglGetProcAddress("eglCreateImageKHR");
    if (!client || !create) return 0;
    const EGLint keep[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
    EGLImageKHR image = create(eglGetCurrentDisplay(), EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID,
                               client(AHardwareBuffer_fromHardwareBuffer(env, buffer)), keep);
    if (image == EGL_NO_IMAGE_KHR) eglGetError(); // ours: nobody else should find it
    return (jlong) image;
}

/** The bound GL_TEXTURE_2D shows [image] from now on. */
JNI(void, show)(JNIEnv *env, jobject self, jlong image) {
    PFNGLEGLIMAGETARGETTEXTURE2DOESPROC target = (PFNGLEGLIMAGETARGETTEXTURE2DOESPROC) eglGetProcAddress("glEGLImageTargetTexture2DOES");
    if (target) target(GL_TEXTURE_2D, (GLeglImageOES) image);
}

JNI(void, destroy)(JNIEnv *env, jobject self, jlong image) {
    PFNEGLDESTROYIMAGEKHRPROC destroy = (PFNEGLDESTROYIMAGEKHRPROC) eglGetProcAddress("eglDestroyImageKHR");
    if (destroy) destroy(eglGetCurrentDisplay(), (EGLImageKHR) image);
}

/** Every buffer [surface] may need, made now: takes as long as that takes. Android calls it a hint. */
JNIEXPORT void JNICALL Java_com_authrec_record_Recorder_allocate(JNIEnv *env, jobject self, jobject surface) {
    ANativeWindow *window = ANativeWindow_fromSurface(env, surface);
    if (!window) return;
    ANativeWindow_tryAllocateBuffers(window);
    ANativeWindow_release(window);
}
