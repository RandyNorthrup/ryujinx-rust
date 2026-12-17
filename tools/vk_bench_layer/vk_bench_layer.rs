// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Zero-overhead Vulkan explicit layer (`VK_LAYER_RYU_bench`) that records exact
//! `QueryPerformanceCounter` timestamps on every `vkQueuePresentKHR` call for
//! apples-to-apples benchmarking of unmodified Vulkan applications (e.g.
//! `ryujinx-rust` vs `Ryubing Canary 1.4.8`).
//!
//! Build with:
//!   rustc --crate-type cdylib -O tools/vk_bench_layer/vk_bench_layer.rs -o tools/vk_bench_layer/vk_bench_layer.dll

#![allow(non_snake_case, non_camel_case_types)]

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

type VkResult = i32;
type VkHandle = *mut c_void;
type PfnVkVoidFunction = Option<unsafe extern "system" fn()>;

const VK_SUCCESS: VkResult = 0;
const VK_ERROR_INITIALIZATION_FAILED: VkResult = -3;
const VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO: u32 = 47;
const VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO: u32 = 48;
const VK_LAYER_LINK_INFO: u32 = 0;

type PfnGetInstanceProcAddr =
    unsafe extern "system" fn(instance: VkHandle, p_name: *const c_char) -> PfnVkVoidFunction;
type PfnGetDeviceProcAddr =
    unsafe extern "system" fn(device: VkHandle, p_name: *const c_char) -> PfnVkVoidFunction;
type PfnCreateInstance = unsafe extern "system" fn(
    p_create_info: *const c_void,
    p_allocator: *const c_void,
    p_instance: *mut VkHandle,
) -> VkResult;
type PfnDestroyInstance =
    unsafe extern "system" fn(instance: VkHandle, p_allocator: *const c_void);
type PfnCreateDevice = unsafe extern "system" fn(
    physical_device: VkHandle,
    p_create_info: *const c_void,
    p_allocator: *const c_void,
    p_device: *mut VkHandle,
) -> VkResult;
type PfnDestroyDevice = unsafe extern "system" fn(device: VkHandle, p_allocator: *const c_void);
type PfnQueuePresentKHR =
    unsafe extern "system" fn(queue: VkHandle, p_present_info: *const c_void) -> VkResult;

#[repr(C)]
struct VkBaseInStructure {
    s_type: u32,
    p_next: *const VkBaseInStructure,
}

#[repr(C)]
struct VkLayerInstanceLink {
    p_next: *mut VkLayerInstanceLink,
    pfn_next_get_instance_proc_addr: Option<PfnGetInstanceProcAddr>,
    pfn_next_get_physical_device_proc_addr: PfnVkVoidFunction,
}

#[repr(C)]
struct VkLayerInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    function: u32,
    p_layer_info: *mut VkLayerInstanceLink,
}

#[repr(C)]
struct VkLayerDeviceLink {
    p_next: *mut VkLayerDeviceLink,
    pfn_next_get_instance_proc_addr: Option<PfnGetInstanceProcAddr>,
    pfn_next_get_device_proc_addr: Option<PfnGetDeviceProcAddr>,
}

#[repr(C)]
struct VkLayerDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    function: u32,
    p_layer_info: *mut VkLayerDeviceLink,
}

#[repr(C)]
pub struct VkNegotiateLayerInterface {
    s_type: u32,
    p_next: *mut c_void,
    loader_layer_interface_version: u32,
    pfn_get_instance_proc_addr: Option<PfnGetInstanceProcAddr>,
    pfn_get_device_proc_addr: Option<PfnGetDeviceProcAddr>,
    pfn_get_physical_device_proc_addr: PfnVkVoidFunction,
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryPerformanceCounter(lpPerformanceCount: *mut i64) -> i32;
    fn QueryPerformanceFrequency(lpFrequency: *mut i64) -> i32;
}

fn qpc_now() -> i64 {
    #[cfg(windows)]
    {
        let mut v: i64 = 0;
        unsafe {
            QueryPerformanceCounter(&mut v);
        }
        v
    }
    #[cfg(not(windows))]
    {
        0
    }
}

fn qpc_freq() -> i64 {
    #[cfg(windows)]
    {
        let mut v: i64 = 1;
        unsafe {
            QueryPerformanceFrequency(&mut v);
        }
        v.max(1)
    }
    #[cfg(not(windows))]
    {
        1
    }
}

#[derive(Clone, Copy)]
struct InstanceDispatch {
    next_gipa: PfnGetInstanceProcAddr,
    next_destroy: Option<PfnDestroyInstance>,
}

#[derive(Clone, Copy)]
struct DeviceDispatch {
    next_gdpa: PfnGetDeviceProcAddr,
    next_destroy: Option<PfnDestroyDevice>,
    next_present: Option<PfnQueuePresentKHR>,
}

struct LoggerState {
    writer: Option<BufWriter<File>>,
    last_flush_qpc: i64,
    freq: i64,
}

static INSTANCES: OnceLock<Mutex<HashMap<usize, InstanceDispatch>>> = OnceLock::new();
static DEVICES: OnceLock<Mutex<HashMap<usize, DeviceDispatch>>> = OnceLock::new();
static LOGGER: OnceLock<Mutex<LoggerState>> = OnceLock::new();
static FRAME_COUNT: AtomicU64 = AtomicU64::new(0);

fn instances() -> &'static Mutex<HashMap<usize, InstanceDispatch>> {
    INSTANCES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn devices() -> &'static Mutex<HashMap<usize, DeviceDispatch>> {
    DEVICES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn logger() -> &'static Mutex<LoggerState> {
    LOGGER.get_or_init(|| {
        let freq = qpc_freq();
        let writer = std::env::var("RYU_BENCH_LOG").ok().and_then(|path| {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(path)
                .ok()?;
            let _ = writeln!(f, "# qpc_freq={freq}");
            let _ = writeln!(f, "frame,qpc_before,qpc_after,result");
            Some(BufWriter::with_capacity(16 * 1024, f))
        });
        Mutex::new(LoggerState {
            writer,
            last_flush_qpc: qpc_now(),
            freq,
        })
    })
}

#[inline]
unsafe fn dispatch_key(handle: VkHandle) -> usize {
    if handle.is_null() {
        0
    } else {
        unsafe { *(handle as *const usize) }
    }
}

fn flush_logger() {
    if let Ok(mut lg) = logger().lock() {
        if let Some(ref mut w) = lg.writer {
            let _ = w.flush();
        }
    }
}

unsafe extern "system" fn hooked_vkCreateInstance(
    p_create_info: *const c_void,
    p_allocator: *const c_void,
    p_instance: *mut VkHandle,
) -> VkResult {
    let mut cur = p_create_info as *const VkBaseInStructure;
    let mut layer_info: Option<std::ptr::NonNull<VkLayerInstanceCreateInfo>> = None;
    while !cur.is_null() {
        let base = unsafe { &*cur };
        if base.s_type == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO {
            let info = cur as *mut VkLayerInstanceCreateInfo;
            if unsafe { (*info).function } == VK_LAYER_LINK_INFO {
                layer_info = std::ptr::NonNull::new(info);
                break;
            }
        }
        cur = base.p_next;
    }
    let Some(mut layer_info) = layer_info else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let link = unsafe { layer_info.as_ref().p_layer_info };
    if link.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let Some(next_gipa) = (unsafe { (*link).pfn_next_get_instance_proc_addr }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    unsafe {
        layer_info.as_mut().p_layer_info = (*link).p_next;
    }

    let fp = unsafe { next_gipa(std::ptr::null_mut(), c"vkCreateInstance".as_ptr()) };
    let Some(fp) = fp else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let next_create: PfnCreateInstance = unsafe { std::mem::transmute(fp) };
    let res = unsafe { next_create(p_create_info, p_allocator, p_instance) };
    if res == VK_SUCCESS && !p_instance.is_null() {
        let inst = unsafe { *p_instance };
        let key = unsafe { dispatch_key(inst) };
        let destroy_fp = unsafe { next_gipa(inst, c"vkDestroyInstance".as_ptr()) };
        let next_destroy: Option<PfnDestroyInstance> =
            destroy_fp.map(|f| unsafe { std::mem::transmute(f) });
        if let Ok(mut map) = instances().lock() {
            map.insert(
                key,
                InstanceDispatch {
                    next_gipa,
                    next_destroy,
                },
            );
        }
        // Eagerly open log file at instance creation.
        let _ = logger();
    }
    res
}

unsafe extern "system" fn hooked_vkDestroyInstance(
    instance: VkHandle,
    p_allocator: *const c_void,
) {
    flush_logger();
    let key = unsafe { dispatch_key(instance) };
    let disp = instances().lock().ok().and_then(|mut m| m.remove(&key));
    if let Some(d) = disp {
        if let Some(destroy) = d.next_destroy {
            unsafe { destroy(instance, p_allocator) };
        }
    }
}

unsafe extern "system" fn hooked_vkCreateDevice(
    physical_device: VkHandle,
    p_create_info: *const c_void,
    p_allocator: *const c_void,
    p_device: *mut VkHandle,
) -> VkResult {
    let mut cur = p_create_info as *const VkBaseInStructure;
    let mut layer_info: Option<std::ptr::NonNull<VkLayerDeviceCreateInfo>> = None;
    while !cur.is_null() {
        let base = unsafe { &*cur };
        if base.s_type == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO {
            let info = cur as *mut VkLayerDeviceCreateInfo;
            if unsafe { (*info).function } == VK_LAYER_LINK_INFO {
                layer_info = std::ptr::NonNull::new(info);
                break;
            }
        }
        cur = base.p_next;
    }
    let Some(mut layer_info) = layer_info else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let link = unsafe { layer_info.as_ref().p_layer_info };
    if link.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let Some(next_gipa) = (unsafe { (*link).pfn_next_get_instance_proc_addr }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_gdpa) = (unsafe { (*link).pfn_next_get_device_proc_addr }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    unsafe {
        layer_info.as_mut().p_layer_info = (*link).p_next;
    }

    let fp = unsafe { next_gipa(std::ptr::null_mut(), c"vkCreateDevice".as_ptr()) };
    let Some(fp) = fp else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let next_create: PfnCreateDevice = unsafe { std::mem::transmute(fp) };
    let res = unsafe { next_create(physical_device, p_create_info, p_allocator, p_device) };
    if res == VK_SUCCESS && !p_device.is_null() {
        let dev = unsafe { *p_device };
        let key = unsafe { dispatch_key(dev) };
        let destroy_fp = unsafe { next_gdpa(dev, c"vkDestroyDevice".as_ptr()) };
        let present_fp = unsafe { next_gdpa(dev, c"vkQueuePresentKHR".as_ptr()) };
        let next_destroy: Option<PfnDestroyDevice> =
            destroy_fp.map(|f| unsafe { std::mem::transmute(f) });
        let next_present: Option<PfnQueuePresentKHR> =
            present_fp.map(|f| unsafe { std::mem::transmute(f) });
        if let Ok(mut map) = devices().lock() {
            map.insert(
                key,
                DeviceDispatch {
                    next_gdpa,
                    next_destroy,
                    next_present,
                },
            );
        }
    }
    res
}

unsafe extern "system" fn hooked_vkDestroyDevice(device: VkHandle, p_allocator: *const c_void) {
    flush_logger();
    let key = unsafe { dispatch_key(device) };
    let disp = devices().lock().ok().and_then(|mut m| m.remove(&key));
    if let Some(d) = disp {
        if let Some(destroy) = d.next_destroy {
            unsafe { destroy(device, p_allocator) };
        }
    }
}

unsafe extern "system" fn hooked_vkQueuePresentKHR(
    queue: VkHandle,
    p_present_info: *const c_void,
) -> VkResult {
    let key = unsafe { dispatch_key(queue) };
    let next_present = devices()
        .lock()
        .ok()
        .and_then(|m| m.get(&key).and_then(|d| d.next_present));

    let t_before = qpc_now();
    let res = if let Some(present) = next_present {
        unsafe { present(queue, p_present_info) }
    } else {
        VK_ERROR_INITIALIZATION_FAILED
    };
    let t_after = qpc_now();

    let frame = FRAME_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if let Ok(mut lg) = logger().lock() {
        let should_flush = frame <= 5 || (t_after - lg.last_flush_qpc) * 5 >= lg.freq;
        if let Some(ref mut w) = lg.writer {
            let _ = writeln!(w, "{frame},{t_before},{t_after},{res}");
            if should_flush {
                let _ = w.flush();
                lg.last_flush_qpc = t_after;
            }
        }
    }
    res
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn vkGetInstanceProcAddr(
    instance: VkHandle,
    p_name: *const c_char,
) -> PfnVkVoidFunction {
    if p_name.is_null() {
        return None;
    }
    let name = unsafe { CStr::from_ptr(p_name) }.to_bytes();
    match name {
        b"vkGetInstanceProcAddr" => {
            return Some(unsafe {
                std::mem::transmute::<PfnGetInstanceProcAddr, unsafe extern "system" fn()>(
                    vkGetInstanceProcAddr,
                )
            });
        }
        b"vkCreateInstance" => {
            return Some(unsafe {
                std::mem::transmute::<PfnCreateInstance, unsafe extern "system" fn()>(
                    hooked_vkCreateInstance,
                )
            });
        }
        b"vkDestroyInstance" => {
            return Some(unsafe {
                std::mem::transmute::<PfnDestroyInstance, unsafe extern "system" fn()>(
                    hooked_vkDestroyInstance,
                )
            });
        }
        b"vkCreateDevice" => {
            return Some(unsafe {
                std::mem::transmute::<PfnCreateDevice, unsafe extern "system" fn()>(
                    hooked_vkCreateDevice,
                )
            });
        }
        b"vkGetDeviceProcAddr" => {
            return Some(unsafe {
                std::mem::transmute::<PfnGetDeviceProcAddr, unsafe extern "system" fn()>(
                    vkGetDeviceProcAddr,
                )
            });
        }
        b"vkDestroyDevice" => {
            return Some(unsafe {
                std::mem::transmute::<PfnDestroyDevice, unsafe extern "system" fn()>(
                    hooked_vkDestroyDevice,
                )
            });
        }
        b"vkQueuePresentKHR" => {
            return Some(unsafe {
                std::mem::transmute::<PfnQueuePresentKHR, unsafe extern "system" fn()>(
                    hooked_vkQueuePresentKHR,
                )
            });
        }
        _ => {}
    }

    let key = unsafe { dispatch_key(instance) };
    let next = instances()
        .lock()
        .ok()
        .and_then(|m| m.get(&key).map(|d| d.next_gipa));
    if let Some(gipa) = next {
        unsafe { gipa(instance, p_name) }
    } else {
        None
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn vkGetDeviceProcAddr(
    device: VkHandle,
    p_name: *const c_char,
) -> PfnVkVoidFunction {
    if p_name.is_null() {
        return None;
    }
    let name = unsafe { CStr::from_ptr(p_name) }.to_bytes();
    match name {
        b"vkGetDeviceProcAddr" => {
            return Some(unsafe {
                std::mem::transmute::<PfnGetDeviceProcAddr, unsafe extern "system" fn()>(
                    vkGetDeviceProcAddr,
                )
            });
        }
        b"vkDestroyDevice" => {
            return Some(unsafe {
                std::mem::transmute::<PfnDestroyDevice, unsafe extern "system" fn()>(
                    hooked_vkDestroyDevice,
                )
            });
        }
        b"vkQueuePresentKHR" => {
            return Some(unsafe {
                std::mem::transmute::<PfnQueuePresentKHR, unsafe extern "system" fn()>(
                    hooked_vkQueuePresentKHR,
                )
            });
        }
        _ => {}
    }

    let key = unsafe { dispatch_key(device) };
    let next = devices()
        .lock()
        .ok()
        .and_then(|m| m.get(&key).map(|d| d.next_gdpa));
    if let Some(gdpa) = next {
        unsafe { gdpa(device, p_name) }
    } else {
        None
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn ryu_bench_negotiate(
    p_version_struct: *mut VkNegotiateLayerInterface,
) -> VkResult {
    if p_version_struct.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let v = unsafe { &mut *p_version_struct };
    if v.loader_layer_interface_version > 2 {
        v.loader_layer_interface_version = 2;
    }
    v.pfn_get_instance_proc_addr = Some(vkGetInstanceProcAddr);
    v.pfn_get_device_proc_addr = Some(vkGetDeviceProcAddr);
    v.pfn_get_physical_device_proc_addr = None;
    VK_SUCCESS
}
