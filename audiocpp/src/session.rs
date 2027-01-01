use std::ffi::c_void;
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

use audiocpp_sys::ffi;
use cxx::UniquePtr;

use crate::error::{check, validate_pcm_frames, Result, Status};
use crate::options::BackendInfo;
use crate::request::Request;
use crate::result::AudioResult;
use crate::stream::{Event, StreamInputKind, StreamOutputKind, StreamPolicy};

type BoxedEventCallback = Box<dyn Fn(&Event) + Send>;

/// Execution session created from a loaded [`crate::Model`].
pub struct Session {
    inner: UniquePtr<ffi::Session>,
    // Double-boxed so the raw pointer passed as `user_data` is a thin pointer
    // whose address stays stable if `Session` is moved.
    event_callback: Option<Box<BoxedEventCallback>>,
}

impl Session {
    pub(crate) fn from_raw(inner: UniquePtr<ffi::Session>) -> Self {
        Self {
            inner,
            event_callback: None,
        }
    }

    /// Model family name of this session.
    pub fn family(&self) -> String {
        ffi::audiocpp_session_family(self.inner.as_ref().unwrap())
    }

    /// Resolved backend and device metadata.
    pub fn backend(&self) -> Result<BackendInfo> {
        let (mut backend, mut device_name, mut device_description) = Default::default();
        let mut device = -1i32;
        check(ffi::audiocpp_session_backend(
            self.inner.as_ref().unwrap(),
            &mut backend,
            &mut device,
            &mut device_name,
            &mut device_description,
        ))?;
        Ok(BackendInfo {
            backend,
            device,
            device_name,
            device_description,
        })
    }

    /// Eagerly prepares backend graphs and buffers for `request`.
    pub fn prepare(&mut self, request: &Request) -> Result<()> {
        check(ffi::audiocpp_session_prepare(
            self.inner.pin_mut(),
            request.as_ffi(),
        ))
    }

    /// Executes an offline request and returns its owned [`AudioResult`].
    pub fn run(&mut self, request: &Request) -> Result<AudioResult> {
        let mut status = Status::ErrRuntime;
        let raw = ffi::audiocpp_session_run(self.inner.pin_mut(), request.as_ffi(), &mut status);
        check(status)?;
        assert!(!raw.is_null(), "audiocpp_session_run returned null on Ok");
        Ok(AudioResult::from_raw(raw))
    }

    /// Whether this session supports native offline batch execution.
    pub fn supports_batch(&self) -> bool {
        ffi::audiocpp_session_supports_batch(self.inner.as_ref().unwrap()) != 0
    }

    /// Executes a native offline batch of requests.
    pub fn run_batch(&mut self, requests: &[&Request]) -> Result<Vec<AudioResult>> {
        let ptrs: Vec<*const ffi::Request> = requests.iter().map(|r| r.as_raw_ptr()).collect();
        let mut status = Status::ErrRuntime;
        let mut list =
            unsafe { ffi::audiocpp_session_run_batch(self.inner.pin_mut(), &ptrs, &mut status) };
        check(status)?;
        assert!(
            !list.is_null(),
            "audiocpp_session_run_batch returned null on Ok"
        );
        let len = ffi::audiocpp_result_list_len(list.as_ref().unwrap());
        Ok((0..len)
            .map(|i| {
                let item = ffi::audiocpp_result_list_take(list.pin_mut(), i);
                assert!(!item.is_null(), "batch result slot {i} was null");
                AudioResult::from_raw(item)
            })
            .collect())
    }

    /// Executes a native offline batch, delivering each borrowed result synchronously to `callback`.
    pub fn run_batch_callback<F>(&mut self, requests: &[&Request], mut callback: F) -> Result<()>
    where
        F: FnMut(usize, &AudioResult),
    {
        extern "C" fn trampoline<F: FnMut(usize, &AudioResult)>(
            index: usize,
            raw_result: usize,
            user_data: *mut c_void,
        ) {
            if user_data.is_null() || raw_result == 0 {
                return;
            }
            let _ = catch_unwind(AssertUnwindSafe(|| {
                let cb = unsafe { &mut *(user_data as *mut F) };
                let raw = unsafe { ffi::audiocpp_result_from_raw_borrowed(raw_result) };
                if !raw.is_null() {
                    let result = AudioResult::from_raw(raw);
                    cb(index, &result);
                }
            }));
        }

        let ptrs: Vec<*const ffi::Request> = requests.iter().map(|r| r.as_raw_ptr()).collect();
        check(unsafe {
            ffi::audiocpp_session_run_batch_callback(
                self.inner.pin_mut(),
                &ptrs,
                trampoline::<F> as *const () as usize,
                (&mut callback as *mut F) as *mut u8,
            )
        })
    }

    /// Queries the streaming input/output policy and preferred chunk size.
    pub fn stream_policy(&self) -> Result<StreamPolicy> {
        let mut input = StreamInputKind::None;
        let mut output = StreamOutputKind::FinalResult;
        let mut preferred_chunk_samples = 0i64;
        let mut preferred_chunk_seconds = 0.0f64;
        check(ffi::audiocpp_stream_policy(
            self.inner.as_ref().unwrap(),
            &mut input,
            &mut output,
            &mut preferred_chunk_samples,
            &mut preferred_chunk_seconds,
        ))?;
        Ok(StreamPolicy {
            input,
            output,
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
        let user_data = (&mut *boxed as *mut BoxedEventCallback) as *mut u8;
        check(unsafe {
            ffi::audiocpp_stream_set_event_callback(
                self.inner.pin_mut(),
                stream_event_trampoline as *const () as usize,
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
            ffi::audiocpp_stream_set_event_callback(self.inner.pin_mut(), 0, ptr::null_mut())
        })?;
        self.event_callback = None;
        Ok(())
    }

    /// Starts (or restarts) a streaming run, optionally seeded with `request`.
    pub fn stream_start(&mut self, request: Option<&Request>) -> Result<()> {
        let req_ptr = request.map_or(ptr::null(), Request::as_raw_ptr);
        check(unsafe { ffi::audiocpp_stream_start(self.inner.pin_mut(), req_ptr) })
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
        let mut status = Status::ErrRuntime;
        let raw = unsafe {
            ffi::audiocpp_stream_push(
                self.inner.pin_mut(),
                samples,
                frames,
                sample_rate,
                channels,
                start_sample,
                want_event,
                &mut status,
            )
        };
        check(status)?;
        Ok((!raw.is_null()).then(|| Event::from_raw(raw)))
    }

    /// Drains the next queued streaming event, returning `Ok(None)` when the queue is empty.
    pub fn stream_next_event(&mut self) -> Result<Option<Event>> {
        let mut status = Status::ErrRuntime;
        let raw = ffi::audiocpp_stream_next_event(self.inner.pin_mut(), &mut status);
        check(status)?;
        Ok((!raw.is_null()).then(|| Event::from_raw(raw)))
    }

    /// Finishes the active stream and returns its final [`AudioResult`], if any.
    pub fn stream_finish(&mut self) -> Result<Option<AudioResult>> {
        let mut status = Status::ErrRuntime;
        let raw = ffi::audiocpp_stream_finish(self.inner.pin_mut(), &mut status);
        check(status)?;
        Ok((!raw.is_null()).then(|| AudioResult::from_raw(raw)))
    }

    /// Resets stream state for reuse.
    pub fn stream_reset(&mut self) -> Result<()> {
        check(ffi::audiocpp_stream_reset(self.inner.pin_mut()))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.event_callback.is_some() && !self.inner.is_null() {
            unsafe {
                let _ = ffi::audiocpp_stream_set_event_callback(
                    self.inner.pin_mut(),
                    0,
                    ptr::null_mut(),
                );
            }
        }
    }
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("family", &self.family())
            .finish()
    }
}

extern "C" fn stream_event_trampoline(raw_event: usize, user_data: *mut c_void) {
    if user_data.is_null() || raw_event == 0 {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let cb = unsafe { &*(user_data as *const BoxedEventCallback) };
        let raw = unsafe { ffi::audiocpp_event_from_raw_borrowed(raw_event) };
        if !raw.is_null() {
            let event = Event::from_raw(raw);
            cb(&event);
        }
    }));
}
