// The first player is the transport. Compare against a second, muted transport
// and correct its position after buffering, seeking or drifting.
let stop = () => {};
const url = (id) => "/api/audio/" + id;
export function stopPlayback() {
  stop();
}
export function listen(box, track, options, report) {
  stop();
  const controller = new AbortController();
  const players = [new Audio(), new Audio()];
  const [a, b] = players;
  a.controls = true;
  a.preload = "metadata";
  a.src = url(track.id);
  b.preload = "metadata";
  b.muted = true;
  const waves = [
    document.createElement("canvas"),
    document.createElement("canvas"),
  ];
  const peaks = [null, null];
  let selected = 0,
    delay = 0;
  const picker = document.createElement("select");
  picker.setAttribute("aria-label", "Comparison recording");
  for (const item of options)
    picker.add(new Option(item.rel_path, String(item.id)));
  const buttons = ["A · Original", "B · Compare"].map((name, i) => {
    const button = document.createElement("button");
    button.textContent = name;
    button.onclick = () => choose(i);
    return button;
  });
  const note = document.createElement("small");
  function sync(force = false) {
    if (!options.length || !b.readyState) return;
    const target = Math.max(0, Math.min(b.duration, a.currentTime - delay));
    if (force || Math.abs(b.currentTime - target) > 0.07)
      b.currentTime = target;
    if (!a.paused && b.paused && target < b.duration) b.play().catch(report);
  }
  function choose(i) {
    selected = i;
    sync(true);
    players.forEach((p, j) => {
      p.muted = i !== j;
      buttons[j].setAttribute("aria-pressed", String(i === j));
    });
    draw();
  }
  function draw() {
    for (const [i, values] of peaks.entries()) {
      if (!values) continue;
      const canvas = waves[i],
        ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      values.forEach((v, j) => {
        ctx.fillStyle =
          j / values.length < players[i].currentTime / players[i].duration
            ? "#bef2a4"
            : i === selected
              ? "#91bda5"
              : "#68766e";
        ctx.fillRect(j * 4, 64 - v, 3, 2 * v);
      });
    }
  }
  async function waveform(i, id) {
    const target = players[i],
      src = target.src;
    const canvas = waves[i];
    peaks[i] = null;
    canvas.hidden = true;
    const resp = await fetch("/api/waveform/" + id, {
      signal: controller.signal,
    });
    if (!resp.ok || target.src !== src) return;
    const values = await resp.json();
    if (target.src !== src) return;
    peaks[i] = values;
    canvas.width = 4 * values.length;
    canvas.height = 128;
    canvas.hidden = false;
    canvas.setAttribute("aria-hidden", "true");
    canvas.onclick = (e) => {
      if (Number.isFinite(target.duration))
        a.currentTime = Math.max(
          0,
          (e.offsetX / canvas.clientWidth) * target.duration + (i ? delay : 0),
        );
    };
    draw();
  }
  function change() {
    const match = options[picker.selectedIndex];
    b.src = url(match.id);
    delay = match.delay || 0;
    note.textContent =
      match.reason +
      (match.delay != null
        ? " · " + (100 * match.score).toFixed(1) + "% correlation"
        : "");
    choose(0);
    waveform(1, match.id).catch(ignoreAbort);
  }
  function ignoreAbort(error) {
    if (error.name !== "AbortError") report(error);
  }
  a.ontimeupdate = () => {
    sync();
    draw();
  };
  a.onseeked = () => sync(true);
  a.onplaying = () => sync(true);
  a.onpause = a.onwaiting = () => b.pause();
  a.onratechange = () => {
    b.playbackRate = a.playbackRate;
  };
  b.oncanplay = () => sync();
  a.onerror = b.onerror = () =>
    report(
      Error(
        "Playback unavailable. Check the recording and browser codec support.",
      ),
    );
  a.onvolumechange = () => {
    b.volume = a.volume;
    if (selected === 1 && !a.muted) choose(0);
  };
  box.append(waves[0], a);
  waveform(0, track.id).catch(ignoreAbort);
  if (options.length) {
    const group = document.createElement("div");
    group.className = "group";
    group.append(...buttons);
    box.append(picker, note, waves[1], group);
    picker.onchange = change;
    change();
  }
  stop = () => {
    controller.abort();
    for (const p of players) {
      p.onerror = null;
      p.pause();
      p.removeAttribute("src");
      p.load();
    }
  };
}
