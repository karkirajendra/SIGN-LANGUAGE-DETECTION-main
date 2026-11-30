// Sends camera frames to the server and shows the recognised sentence and confidence bars.
(function () {
  var script = document.currentScript;
  var frameUrl = script.dataset.frameUrl;
  var stopUrl = script.dataset.stopUrl;
  var INTERVAL_MS = 200; // about five frames a second

  var video = document.getElementById('preview');
  var canvas = document.getElementById('frame-canvas');
  var startButton = document.getElementById('start');
  var stopButton = document.getElementById('stop');
  var sentence = document.getElementById('sentence');
  var hands = document.getElementById('hands');
  var error = document.getElementById('error');
  var stream = null;
  var timer = null;
  var busy = false;

  function csrf() {
    return document.querySelector('[name=csrfmiddlewaretoken]').value;
  }
  function showError(message) {
    error.textContent = message;
    error.className = 'flash bad';
  }
  function render(state) {
    sentence.innerHTML = (state.sentence && state.sentence.length) ? state.sentence.join(' ') : '&nbsp;';
    hands.textContent = state.hands ? 'Hands detected' : 'No hands';
    hands.className = 'badge ' + (state.hands ? 'ok' : 'warn');
    if (state.probabilities) {
      state.probabilities.forEach(function (p, i) {
        var pct = Math.round(p * 100);
        document.getElementById('bar-' + i).style.width = pct + '%';
        document.getElementById('pct-' + i).textContent = pct + '%';
      });
    }
  }
  function sendFrame() {
    if (busy || !stream || video.readyState < 2) { return; }
    busy = true;
    var ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(function (blob) {
      var form = new FormData();
      form.append('frame', blob, 'frame.jpg');
      fetch(frameUrl, { method: 'POST', body: form, credentials: 'same-origin', headers: { 'X-CSRFToken': csrf() } })
        .then(function (r) { return r.json().then(function (d) { return { ok: r.ok, data: d }; }); })
        .then(function (res) {
          if (res.ok) { render(res.data); } else { showError(res.data.error || 'Recognition failed.'); stop(); }
        })
        .catch(function () { showError('Lost the connection to the server.'); stop(); })
        .finally(function () { busy = false; });
    }, 'image/jpeg', 0.7);
  }
  function start() {
    error.className = 'flash bad hidden';
    navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false })
      .then(function (s) {
        stream = s;
        video.srcObject = s;
        return video.play();
      })
      .then(function () {
        startButton.disabled = true;
        stopButton.disabled = false;
        timer = setInterval(sendFrame, INTERVAL_MS);
      })
      .catch(function (err) { showError('Could not use the camera: ' + err.message); });
  }
  function stop() {
    if (timer) { clearInterval(timer); timer = null; }
    if (stream) { stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; }
    video.srcObject = null;
    startButton.disabled = false;
    stopButton.disabled = true;
    hands.textContent = 'Stopped';
    hands.className = 'badge info';
    fetch(stopUrl, { method: 'POST', credentials: 'same-origin', headers: { 'X-CSRFToken': csrf() } });
  }

  if (canvas) {
    canvas.width = 640;
    canvas.height = 480;
    startButton.addEventListener('click', start);
    stopButton.addEventListener('click', stop);
  }
})();
