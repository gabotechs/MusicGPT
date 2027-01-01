use std::ffi::c_void;
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::{self, NonNull};

use audiocpp_sys::{
    audiocpp_event, audiocpp_request, audiocpp_result, audiocpp_session,
    audiocpp_stream_input_kind, audiocpp_stream_output_kind, lib,
};

use crate::error::{check, cstr_to_string, validate_pcm_frames, Result};
use crate::options::BackendInfo;
use crate::request::Request;
use crate::result::AudioResult;
use crate::stream::{Event, StreamInputKind, StreamOutputKind, StreamPolicy};

type BoxedEventCallback = Box<dyn Fn(&Event) + Send>;

/// Execution session created from a loaded [`crate::Model`].
pub struct Session {
    raw: NonNull<audiocpp_session>,
    // Double-boxed so the raw pointer passed as `user_data` is a thin pointer
    // whose address stays stable if `Session` is moved.
    event_callback: Option<Box<BoxedEventCallback>>,
}

unsafe impl Send for Session {}

impl Session {
    pub(crate) fn from_raw(raw: NonNull<audiocpp_session>) -> Self {
        Self {
            raw,
            event_callback: None,
        }
    }

    /// Model family name of this session.
    pub fn family(&self) -> String {
        cstr_to_string(unsafe { lib().audiocpp_session_family(self.raw.as_ptr()) })
    }

    /// Resolved backend and device metadata.
    pub fn backend(&self) -> Result<BackendInfo> {
        let (mut backend, mut device_name, mut device_description) =
            (ptr::null(), ptr::null(), ptr::null());
        let mut device = -1i32;
        check(unsafe {
            lib().audiocpp_session_backend(
                self.raw.as_ptr(),
                &mut backend,
                &mut device,
                &mut device_name,
                &mut device_description,
            )
        })?;
        Ok(BackendInfo {
            backend: cstr_to_string(backend),
            device,
            device_name: cstr_to_string(device_name),
            device_description: cstr_to_string(device_description),
        })
    }

    /// Eagerly prepares backend graphs and buffers for `request`.
    pub fn prepare(&mut self, request: &Request) -> Result<()> {
        check(unsafe { lib().audiocpp_session_prepare(self.raw.as_ptr(), request.as_raw_ptr()) })
    }

    /// Executes an offline request and returns its owned [`AudioResult`].
    pub fn run(&mut self, request: &Request) -> Result<AudioResult> {
        let mut raw = ptr::null_mut();
        check(unsafe {
            lib().audiocpp_session_run(self.raw.as_ptr(), request.as_raw_ptr(), &mut raw)
        })?;
        let raw = NonNull::new(raw).expect("audiocpp_session_run returned null on Ok");
        Ok(AudioResult::from_owned(raw))
    }

    /// Whether this session supports native offline batch execution.
    pub fn supports_batch(&self) -> bool {
        unsafe { lib().audiocpp_session_supports_batch(self.raw.as_ptr()) != 0 }
    }

    /// Executes a native offline batch of requests.
    pub fn run_batch(&mut self, requests: &[&Request]) -> Result<Vec<AudioResult>> {
        let ptrs: Vec<*const audiocpp_request> = requests.iter().map(|r| r.as_raw_ptr()).collect();
        let mut out: Vec<*mut audiocpp_result> = vec![ptr::null_mut(); ptrs.len()];
        let req_ptr = if ptrs.is_empty() {
            ptr::null()
        } else {
            ptrs.as_ptr()
        };
        let out_ptr = if out.is_empty() {
            ptr::null_mut()
        } else {
            out.as_mut_ptr()
        };

        check(unsafe {
            lib().audiocpp_session_run_batch(self.raw.as_ptr(), req_ptr, ptrs.len(), out_ptr)
        })?;
        Ok(out
            .into_iter()
            .enumerate()
            .map(|(i, slot)| {
                let raw =
                    NonNull::new(slot).unwrap_or_else(|| panic!("batch result slot {i} was null"));
                AudioResult::from_owned(raw)
            })
            .collect())
    }

    /// Executes a native offline batch, delivering each borrowed result synchronously to `callback`.
    pub fn run_batch_callback<F>(&mut self, requests: &[&Request], mut callback: F) -> Result<()>
    where
        F: FnMut(usize, &AudioResult),
    {
        unsafe extern "C" fn trampoline<F: FnMut(usize, &AudioResult)>(
            index: usize,
            raw_result: *const audiocpp_result,
            user_data: *mut c_void,
        ) {
            let Some(raw) = NonNull::new(raw_result as *mut audiocpp_result) else {
                return;
            };
            if user_data.is_null() {
                return;
            }
            let _ = catch_unwind(AssertUnwindSafe(|| {
                let cb = unsafe { &mut *(user_data as *mut F) };
                let result = unsafe { AudioResult::from_borrowed(raw) };
                cb(index, &result);
            }));
        }

        let ptrs: Vec<*const audiocpp_request> = requests.iter().map(|r| r.as_raw_ptr()).collect();
        let req_ptr = if ptrs.is_empty() {
            ptr::null()
        } else {
            ptrs.as_ptr()
        };
        check(unsafe {
            lib().audiocpp_session_run_batch_callback(
                self.raw.as_ptr(),
                req_ptr,
                ptrs.len(),
                Some(trampoline::<F>),
                (&mut callback as *mut F) as *mut c_void,
            )
        })
    }

    /// Queries the streaming input/output policy and preferred chunk size.
    pub fn stream_policy(&self) -> Result<StreamPolicy> {
        let mut input = audiocpp_stream_input_kind::AUDIOCPP_STREAM_INPUT_NONE;
        let mut output = audiocpp_stream_output_kind::AUDIOCPP_STREAM_OUTPUT_FINAL_RESULT;
        let mut preferred_chunk_samples = 0i64;
        let mut preferred_chunk_seconds = 0.0f64;
        check(unsafe {
            lib().audiocpp_stream_policy(
                self.raw.as_ptr(),
                &mut input,
                &mut output,
                &mut preferred_chunk_samples,
                &mut preferred_chunk_seconds,
            )
        })?;
        Ok(StreamPolicy {
            input: StreamInputKind::from(input),
            output: StreamOutputKind::from(output),
            preferred_chunk_samples,
            preferred_chunk_seconds,
        })
    }

    /// Registers a push streaming event callback. Replaces any previously registered callback.
    pub fn set_event_callback<F>(&mut self, callback: F) -> Result<()>
    where
        F: Fn(&Event) + Send + 'static,
    {
        let mut boxed: Box<BoxedEventCallback> = Box::new(Box::new(callback));
        let user_data = (&mut *boxed as *mut BoxedEventCallback) as *mut c_void;
        check(unsafe {
            lib().audiocpp_stream_set_event_callback(
                self.raw.as_ptr(),
                Some(stream_event_trampoline),
                user_data,
            )
        })?;
        // Only drop the previous callback after C++ has switched to the new pointer.
        self.event_callback = Some(boxed);
        Ok(())
    }

    /// Clears any registered push streaming event callback.
    pub fn clear_event_callback(&mut self) -> Result<()> {
        check(unsafe {
            lib().audiocpp_stream_set_event_callback(self.raw.as_ptr(), None, ptr::null_mut())
        })?;
        self.event_callback = None;
        Ok(())
    }

    /// Starts (or restarts) a streaming run, optionally seeded with `request`.
    pub fn stream_start(&mut self, request: Option<&Request>) -> Result<()> {
        let req_ptr = request.map_or(ptr::null(), Request::as_raw_ptr);
        check(unsafe { lib().audiocpp_stream_start(self.raw.as_ptr(), req_ptr) })
    }

    /// Pushes one interleaved float PCM chunk into the stream.
    ///
    /// Pass `want_event = true` to receive any immediately produced [`Event`].
    pub fn stream_push(
        &mut self,
        samples: &[f32],
        sample_rate: i32,
        channels: i32,
        start_sample: i64,
        want_event: bool,
    ) -> Result<Option<Event>> {
        let frames = validate_pcm_frames(samples, channels)?;
        let samples_ptr = if samples.is_empty() {
            ptr::null()
        } else {
            samples.as_ptr()
        };
        let mut raw_event = ptr::null_mut();
        let out_ptr = if want_event {
            &mut raw_event as *mut *mut audiocpp_event
        } else {
            ptr::null_mut()
        };
        check(unsafe {
            lib().audiocpp_stream_push(
                self.raw.as_ptr(),
                samples_ptr,
                frames,
                sample_rate,
                channels,
                start_sample,
                out_ptr,
            )
        })?;
        Ok(NonNull::new(raw_event).map(Event::from_owned))
    }

    /// Drains the next queued streaming event, returning `Ok(None)` when the queue is empty.
    pub fn stream_next_event(&mut self) -> Result<Option<Event>> {
        let mut raw = ptr::null_mut();
        check(unsafe { lib().audiocpp_stream_next_event(self.raw.as_ptr(), &mut raw) })?;
        Ok(NonNull::new(raw).map(Event::from_owned))
    }

    /// Finishes the active stream and returns its final [`AudioResult`], if any.
    pub fn stream_finish(&mut self) -> Result<Option<AudioResult>> {
        let mut raw = ptr::null_mut();
        check(unsafe { lib().audiocpp_stream_finish(self.raw.as_ptr(), &mut raw) })?;
        Ok(NonNull::new(raw).map(AudioResult::from_owned))
    }

    /// Resets stream state for reuse.
    pub fn stream_reset(&mut self) -> Result<()> {
        check(unsafe { lib().audiocpp_stream_reset(self.raw.as_ptr()) })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.event_callback.is_some() {
            unsafe {
                let _ = lib().audiocpp_stream_set_event_callback(
                    self.raw.as_ptr(),
                    None,
                    ptr::null_mut(),
                );
            }
        }
        unsafe { lib().audiocpp_session_free(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("family", &self.family())
            .finish()
    }
}

unsafe extern "C" fn stream_event_trampoline(
    raw_event: *const audiocpp_event,
    user_data: *mut c_void,
) {
    let Some(raw) = NonNull::new(raw_event as *mut audiocpp_event) else {
        return;
    };
    if user_data.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let cb = unsafe { &*(user_data as *const BoxedEventCallback) };
        let event = unsafe { Event::from_borrowed(raw) };
        cb(&event);
    }));
}
