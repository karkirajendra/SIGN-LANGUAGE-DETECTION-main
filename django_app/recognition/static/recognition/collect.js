// Records one sign from the browser camera and uploads its frames to the server.
(function () {
  var RECORD_SECONDS = 2;
  var FPS = 15;
  var FRAMES = RECORD_SECONDS * FPS; // 30 frames, the same length the model uses
  var script = document.currentScript;
  var url = script.dataset.url;

  var video = document.getElementById('preview');
  var overlay = document.getElementById('overlay');
  var button = document.getElementById('record');
  var sign = document.getElementById('sign');
  var status = document.getElementById('status');
  var result = document.getElementById('result');
  var canvas = document.createElement('canvas');
  var stream = null;

  function csrf() {
    return document.querySelector('[name=csrfmiddlewaretoken]').value;
  }
  function sleep(ms) {
    return new Promise(function (resolve) { setTimeout(resolve, ms); });
  }
  function ensureCamera() {
    if (stream) { return Promise.resolve(); }
    return navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false })
      .then(function (s) { stream = s; video.srcObject = s; return video.play(); });
  }
  function grab() {
    return new Promise(function (resolve) {
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
      canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob(resolve, 'image/jpeg', 0.8);
    });
  }
  function show(message, kind) {
    result.textContent = message;
    result.className = 'flash ' + kind;
  }

  async function record() {
    button.disabled = true;
    result.className = 'flash hidden';
    try {
      await ensureCamera();
      for (var n = 3; n > 0; n--) {
        overlay.textContent = String(n);
        status.textContent = 'Get ready…';
        await sleep(1000);
      }
      overlay.textContent = '';
      status.textContent = 'Recording. Sign now.';
      var frames = [];
      var interval = 1000 / FPS;
      for (var i = 0; i < FRAMES; i++) {
        var started = performance.now();
        frames.push(await grab());
        var wait = interval - (performance.now() - started);
        if (wait > 0) { await sleep(wait); }
      }
      status.textContent = 'Checking hands…';
      var form = new FormData();
      form.append('sign', sign.value);
      frames.forEach(function (blob) { form.append('frame', blob, 'frame.jpg'); });
      var response = await fetch(url, {
        method: 'POST', body: form, credentials: 'same-origin', headers: { 'X-CSRFToken': csrf() },
      });
      var data = await response.json();
      if (data.saved) {
        show(data.message, 'ok');
        setTimeout(function () { window.location.reload(); }, 1200);
      } else {
        show(data.message || data.error || 'Not saved.', 'warn');
      }
      status.textContent = '';
    } catch (err) {
      status.textContent = '';
      show('Could not record: ' + err.message + '. Check that the camera is allowed for this site.', 'bad');
    } finally {
      overlay.textContent = '';
      button.disabled = false;
    }
  }

  button.addEventListener('click', record);
})();
