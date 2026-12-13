#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <IOSurface/IOSurface.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <copyfile.h>

static Class g_ANEDesc = nil;
static Class g_ANEInMem = nil;
static Class g_ANEReq = nil;
static Class g_ANEIO = nil;
static bool g_initialized = false;
static pthread_mutex_t g_init_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct AneKernel {
    id model;
    IOSurfaceRef ioIn;
    IOSurfaceRef ioOut;
    id request;
    NSString *tmpDir;
    size_t inBytes;
    size_t outBytes;
} AneKernel;

int ane_rt_init(void) {
    pthread_mutex_lock(&g_init_mu);
    if (g_initialized) {
        pthread_mutex_unlock(&g_init_mu);
        return 0;
    }
    void *h = dlopen(
        "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
        RTLD_NOW);
    if (!h) {
        fprintf(stderr, "ane_rt: dlopen AppleNeuralEngine.framework failed\n");
        pthread_mutex_unlock(&g_init_mu);
        return -1;
    }
    g_ANEDesc  = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_ANEInMem = NSClassFromString(@"_ANEInMemoryModel");
    g_ANEReq   = NSClassFromString(@"_ANERequest");
    g_ANEIO    = NSClassFromString(@"_ANEIOSurfaceObject");
    if (!g_ANEDesc || !g_ANEInMem || !g_ANEReq || !g_ANEIO) {
        fprintf(stderr, "ane_rt: failed to resolve ANE classes\n");
        pthread_mutex_unlock(&g_init_mu);
        return -1;
    }
    g_initialized = true;
    pthread_mutex_unlock(&g_init_mu);
    return 0;
}

static IOSurfaceRef create_surface(size_t bytes) {
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(bytes),
        (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow: @(bytes),
        (id)kIOSurfaceAllocSize: @(bytes),
        (id)kIOSurfacePixelFormat: @0
    });
}

static BOOL copy_dir_contents(NSFileManager *fm, NSString *src, NSString *dst) {
    [fm removeItemAtPath:dst error:nil];
    if (copyfile([src UTF8String], [dst UTF8String], NULL,
                 COPYFILE_ALL | COPYFILE_RECURSIVE | COPYFILE_CLONE) == 0) {
        return YES;
    }
    NSError *e = nil;
    return [fm copyItemAtPath:src toPath:dst error:&e];
}

AneKernel *ane_rt_load_or_compile(
    const char *cache_dir_c,
    const char *cache_key_c,
    const char *mil_text, size_t mil_len,
    const uint8_t *weight_data, size_t weight_len,
    size_t in_bytes, size_t out_bytes,
    int *out_from_cache)
{
    if (out_from_cache) *out_from_cache = 0;
    @autoreleasepool {
        if (ane_rt_init() != 0) return NULL;
        NSError *e = nil;
        NSData *milData = [NSData dataWithBytes:mil_text length:mil_len];
        NSDictionary *wdict = @{};
        NSData *wbData = nil;
        if (weight_data && weight_len > 0) {
            wbData = [NSData dataWithBytesNoCopy:(void *)weight_data length:weight_len freeWhenDone:NO];
            wdict = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wbData}};
        }
        id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
            g_ANEDesc, @selector(modelWithMILText:weights:optionsPlist:),
            milData, wdict, nil);
        if (!desc) {
            fprintf(stderr, "ane_rt: modelWithMILText failed\n");
            return NULL;
        }
        id mdl = ((id(*)(Class,SEL,id))objc_msgSend)(
            g_ANEInMem, @selector(inMemoryModelWithDescriptor:), desc);
        if (!mdl) {
            fprintf(stderr, "ane_rt: inMemoryModelWithDescriptor failed\n");
            return NULL;
        }
        id hx = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
        NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
        NSFileManager *fm = [NSFileManager defaultManager];

        NSString *cachePath = nil;
        if (cache_dir_c && cache_key_c && cache_dir_c[0] && cache_key_c[0]) {
            NSString *cd = [NSString stringWithUTF8String:cache_dir_c];
            NSString *ck = [NSString stringWithUTF8String:cache_key_c];
            cachePath = [cd stringByAppendingPathComponent:ck];
        }

        BOOL loaded = NO;
        // 优先尝试从磁盘缓存直接恢复并加载（跳过编译）
        if (cachePath && [fm fileExistsAtPath:[cachePath stringByAppendingPathComponent:@"net.plist"]]) {
            if (copy_dir_contents(fm, cachePath, td)) {
                BOOL exists = ((BOOL(*)(id,SEL))objc_msgSend)(mdl, @selector(compiledModelExists));
                if (exists) {
                    e = nil;
                    loaded = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
                        mdl, @selector(loadWithQoS:options:error:), 21, @{}, &e);
                    if (loaded) {
                        if (out_from_cache) *out_from_cache = 1;
                    } else {
                        fprintf(stderr, "ane_rt: cached load failed, recompiling: %s\n",
                                e ? [[e localizedDescription] UTF8String] : "unknown");
                        [fm removeItemAtPath:td error:nil];
                    }
                } else {
                    [fm removeItemAtPath:td error:nil];
                }
            }
        }

        // 未命中缓存或缓存失效时重新编译并写入缓存
        if (!loaded) {
            [fm removeItemAtPath:td error:nil];
            [fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
                withIntermediateDirectories:YES attributes:nil error:nil];
            [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
            if (wbData) {
                [wbData writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
            }
            e = nil;
            BOOL compiled = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
                mdl, @selector(compileWithQoS:options:error:), 21, @{}, &e);
            if (!compiled) {
                fprintf(stderr, "ane_rt: compileWithQoS failed: %s\n",
                        e ? [[e description] UTF8String] : "unknown");
                [fm removeItemAtPath:td error:nil];
                return NULL;
            }
            // 保存编译产物到持久化缓存目录
            if (cachePath) {
                NSString *parent = [cachePath stringByDeletingLastPathComponent];
                [fm createDirectoryAtPath:parent withIntermediateDirectories:YES attributes:nil error:nil];
                NSString *staging = [cachePath stringByAppendingFormat:@".tmp.%d", getpid()];
                if (copy_dir_contents(fm, td, staging)) {
                    [fm removeItemAtPath:cachePath error:nil];
                    [fm moveItemAtPath:staging toPath:cachePath error:nil];
                } else {
                    [fm removeItemAtPath:staging error:nil];
                }
            }
            e = nil;
            loaded = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
                mdl, @selector(loadWithQoS:options:error:), 21, @{}, &e);
            if (!loaded) {
                usleep(100000);
                e = nil;
                loaded = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
                    mdl, @selector(loadWithQoS:options:error:), 21, @{}, &e);
            }
            if (!loaded) {
                fprintf(stderr, "ane_rt: loadWithQoS failed: %s\n",
                        e ? [[e description] UTF8String] : "unknown");
                [fm removeItemAtPath:td error:nil];
                return NULL;
            }
        }

        AneKernel *k = (AneKernel *)calloc(1, sizeof(AneKernel));
        k->model = mdl;
        k->tmpDir = td;
        k->inBytes = in_bytes;
        k->outBytes = out_bytes;
        k->ioIn = create_surface(in_bytes);
        k->ioOut = create_surface(out_bytes);
        if (!k->ioIn || !k->ioOut) {
            fprintf(stderr, "ane_rt: IOSurfaceCreate failed\n");
            if (k->ioIn) CFRelease(k->ioIn);
            if (k->ioOut) CFRelease(k->ioOut);
            ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(mdl, @selector(unloadWithQoS:error:), 21, &e);
            [fm removeItemAtPath:td error:nil];
            k->model = nil; k->tmpDir = nil;
            free(k);
            return NULL;
        }
        id wIn = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(g_ANEIO, @selector(objectWithIOSurface:), k->ioIn);
        id wOut = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(g_ANEIO, @selector(objectWithIOSurface:), k->ioOut);
        k->request = ((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(
            g_ANEReq,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[wIn], @[@0], @[wOut], @[@0], nil, nil, @0);
        return k;
    }
}

bool ane_rt_eval(AneKernel *k, const void *in_buf, size_t in_bytes, void *out_buf, size_t out_bytes) {
    if (!k || !k->model || in_bytes != k->inBytes || out_bytes != k->outBytes) return false;
    @autoreleasepool {
        IOSurfaceLock(k->ioIn, 0, NULL);
        memcpy(IOSurfaceGetBaseAddress(k->ioIn), in_buf, in_bytes);
        IOSurfaceUnlock(k->ioIn, 0, NULL);

        NSError *e = nil;
        BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
            k->model, @selector(evaluateWithQoS:options:request:error:),
            21, @{}, k->request, &e);
        if (!ok) {
            fprintf(stderr, "ane_rt: evaluateWithQoS failed: %s\n",
                    e ? [[e description] UTF8String] : "unknown");
            return false;
        }

        IOSurfaceLock(k->ioOut, kIOSurfaceLockReadOnly, NULL);
        memcpy(out_buf, IOSurfaceGetBaseAddress(k->ioOut), out_bytes);
        IOSurfaceUnlock(k->ioOut, kIOSurfaceLockReadOnly, NULL);
        return true;
    }
}

void ane_rt_free(AneKernel *k) {
    if (!k) return;
    @autoreleasepool {
        NSError *e = nil;
        if (k->model) {
            ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(
                k->model, @selector(unloadWithQoS:error:), 21, &e);
        }
        if (k->ioIn) CFRelease(k->ioIn);
        if (k->ioOut) CFRelease(k->ioOut);
        if (k->tmpDir) {
            [[NSFileManager defaultManager] removeItemAtPath:k->tmpDir error:nil];
        }
        k->model = nil;
        k->request = nil;
        k->tmpDir = nil;
        free(k);
    }
}
