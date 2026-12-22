import { listen, stopPlayback } from "./player.js";
const el = (id) => document.getElementById(id);
const titles = {
  library: "Recordings",
  review: "Compare recordings",
  gems: "Hidden gems",
  families: "Song families",
  albums: "Albums",
  history: "Export history",
  archived: "Archived recordings",
  missing: "Missing recordings",
};
const choices = { auto: "Automatic", winner: "Keep", rejected: "Exclude" };
const sortBy = { families: "family", gems: "gems" };
const selected = new Map();
let state,
  view = "library",
  offset = 0,
  generation = 0,
  family = null,
  active = null,
  timer,
  searchTimer,
  pending = false;
const size = 40;
const ref = (t) => ({ id: t.id, digest: t.digest });
const label = (t) => t.release_title || t.source_title || t.rel_path;
const time = (s) =>
  s == null
    ? "—"
    : Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
const percent = (x) => (x == null ? "—" : Math.round(x * 100) + "%");
const filters = () => Object.fromEntries(new FormData(el("filters")));
function node(parent, tag, text = "", cls = "") {
  const child = document.createElement(tag);
  child.textContent = text;
  if (cls) child.className = cls;
  parent.append(child);
  return child;
}
function button(parent, text, action, cls = "") {
  const b = node(parent, "button", text, cls);
  b.type = "button";
  b.onclick = async () => {
    try {
      await action();
    } catch (error) {
      report(error);
    }
  };
  return b;
}
function select(parent, items, value, name) {
  const s = node(parent, "select");
  s.setAttribute("aria-label", name);
  for (const [key, text] of Object.entries(items)) s.add(new Option(text, key));
  s.value = value;
  return s;
}
function report(err) {
  el(el("modal").open ? "issue" : "notice").textContent = err.message;
}
async function api(url, body) {
  const file = body instanceof File;
  const resp = await fetch(
    url,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: file ? {} : { "Content-Type": "application/json" },
          body: file ? body : JSON.stringify(body),
        },
  );
  if (!resp.ok) {
    const detail = (await resp.json().catch(() => ({}))).detail;
    throw Error(
      Array.isArray(detail)
        ? detail.map((i) => i.msg).join(", ")
        : detail || "Request failed. Refresh and retry.",
    );
  }
  return resp.json();
}
function modal(title) {
  el("modalTitle").textContent = title;
  el("content").replaceChildren();
  el("issue").textContent = "";
  el("modal").showModal();
  return el("content");
}
el("close").onclick = () => el("modal").close();
el("details").onclick = () =>
  node(
    modal("Run details and export plan"),
    "pre",
    JSON.stringify(state, null, 2),
  );
async function saved(message) {
  el("modal").close();
  selected.clear();
  await refresh();
  el("notice").textContent = message + " Run a preview to refresh albums.";
}
async function choose(tracks, choice) {
  await api("/api/choices", { choice, tracks: tracks.map(ref) });
  await saved("Selection saved.");
}
function bulk() {
  const bar = el("bulk");
  bar.replaceChildren();
  bar.hidden = !selected.size || view === "history";
  if (bar.hidden) return;
  node(bar, "strong", selected.size + " selected");
  for (const [k, v] of Object.entries(choices))
    button(bar, v, () => choose([...selected.values()], k));
  button(
    bar,
    "Create album",
    () => editor(null, [...selected.values()]),
    "primary",
  );
  button(bar, "Clear", () => {
    selected.clear();
    return load();
  });
}
function corrections(t) {
  const content = modal("Correct classification");
  node(
    content,
    "p",
    "Leave fields blank to use automatic results. Separate moods and instruments with commas.",
  );
  const form = node(content, "form", "", "stack");
  const inputs = {};
  for (const [k, name] of Object.entries({
    title: "Title",
    genre: "Genre",
    voice: "Voice",
    language: "Language code",
    moods: "Moods",
    instruments: "Instruments",
  })) {
    const row = node(form, "label", name);
    const value = t.changes[k] || "";
    if (k === "voice")
      inputs[k] = select(
        row,
        {
          "": "Automatic",
          vocal: "Vocal",
          instrumental: "Instrumental",
          backing_chops: "Backing vocals",
        },
        value,
        name,
      );
    else {
      const input = (inputs[k] = node(row, "input"));
      input.value = Array.isArray(value) ? value.join(", ") : value;
      input.placeholder =
        {
          title: label(t),
          genre: t.primary_genre,
          language: t.vocal_language,
          moods: t.moods,
          instruments: t.instruments,
        }[k] || "";
    }
  }
  node(form, "button", "Save corrections", "primary");
  form.onsubmit = async (e) => {
    e.preventDefault();
    const body = ref(t);
    for (const [k, i] of Object.entries(inputs))
      body[k] = ["instruments", "moods"].includes(k)
        ? i.value
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean)
        : i.value;
    try {
      await api("/api/corrections", body);
      await saved("Corrections saved.");
    } catch (err) {
      report(err);
    }
  };
}
let opener;
function focusPlayer() {
  opener = document.activeElement;
  const heading = el("inspector").querySelector("h2");
  heading.tabIndex = -1;
  heading.focus({ preventScroll: true });
  el("inspector").scrollTop = 0;
  el("inspector").scrollIntoView({ block: "nearest" });
}
function closePlayer() {
  clearPlayer();
  opener?.focus();
}
function clearPlayer() {
  stopPlayback();
  el("inspector").hidden = true;
  active = null;
  document
    .querySelectorAll("tr.active")
    .forEach((row) => row.classList.remove("active"));
}
async function inspect(t, scroll = false) {
  const box = el("inspector");
  stopPlayback();
  active = t;
  for (const row of document.querySelectorAll("tr[data-id]"))
    row.classList.toggle("active", Number(row.dataset.id) === t.id);
  box.hidden = false;
  box.replaceChildren();
  const title = node(box, "div");
  node(title, "h2", label(t));
  node(title, "small", t.rel_path);
  if (t.review_reason) node(box, "p", t.review_reason);
  const player = node(box, "div", "", "stack");
  const meta = node(box, "dl");
  for (const [key, value] of Object.entries({
    Format: [t.codec_name, time(t.duration_sec)].filter(Boolean).join(" · "),
    Genre: t.primary_genre || t.genres[0]?.[0],
    "Model estimate": t.genres[0]
      ? t.genres[0][0] + " " + percent(t.genres[0][1])
      : null,
    Voice: [t.vocal_status, t.vocal_language, percent(t.voice_prob_mean)]
      .filter(Boolean)
      .join(" · "),
    "Tempo & key": [t.bpm && Math.round(t.bpm) + " BPM", t.camelot]
      .filter(Boolean)
      .join(" · "),
    Loudness: t.lufs != null ? t.lufs + " LUFS" : null,
    Energy: t.energy_level && t.energy_level + "/10",
    Instruments: t.instruments.join(", "),
    Moods: t.moods.join(", "),
    Quality: t.quality_score,
    Originality: percent(t.uniqueness_score),
    "Gem score": t.gem_score,
    Album: t.album,
  })) {
    if (value != null && value !== "") {
      node(meta, "dt", key);
      node(meta, "dd", value);
    }
  }
  if (t.family_reason)
    node(
      box,
      "p",
      (t.recommended === t.id ? "Recommended by quality · " : "") +
        t.family_reason,
      "mark",
    );
  const controls = node(box, "div", "", "group");
  button(controls, "Correct tags", () => corrections(t));
  if (t.family_id)
    button(controls, "View family", () => navigate("families", t.family_id));
  button(controls, "Close player", closePlayer);
  if (scroll) focusPlayer();
  const options = await api("/api/compare/" + t.id);
  if (active === t) listen(player, t, options, report);
}
function table(items) {
  const box = node(el("list"), "div", "", "table");
  box.tabIndex = 0;
  box.setAttribute("role", "region");
  box.setAttribute("aria-label", "Recording results");
  const table = node(box, "table"),
    head = node(node(table, "thead"), "tr");
  const sort = el("sort").value;
  const score =
    sort === "quality"
      ? "Quality"
      : sort === "originality"
        ? "Originality"
        : "Gem";
  const columns = [
    "Select",
    "Recording",
    "Genre",
    "Length",
    score,
    "Selection",
  ];
  const classes = ["", "", "secondary", "compact", "compact", ""];
  columns.forEach((v, i) => {
    node(head, "th", v, classes[i]).scope = "col";
  });
  const body = node(table, "tbody");
  for (const t of items) {
    const row = node(body, "tr");
    row.dataset.id = t.id;
    const cell = node(row, "td");
    const name = node(row, "th");
    name.scope = "row";
    if (t.available) {
      const check = node(cell, "input");
      check.type = "checkbox";
      check.setAttribute("aria-label", "Select " + t.rel_path);
      check.checked = selected.has(t.id);
      check.onchange = () => {
        if (check.checked) selected.set(t.id, t);
        else selected.delete(t.id);
        bulk();
      };
      button(name, label(t), () => inspect(t, true), "link");
    } else node(name, "strong", label(t));
    const status = !t.available
      ? t.current_path
        ? "Archived · " + t.current_path
        : "Missing"
      : t.review_reason ||
        (view === "families" && t.family_reason) ||
        t.relationship ||
        t.source_artist ||
        t.rel_path;
    node(name, "small", status, t.status === "review" ? "mark" : "");
    if (t.recommended === t.id) node(name, "small", "Recommended take", "mark");
    node(row, "td", t.primary_genre || "—", "secondary");
    node(row, "td", time(t.duration_sec), "compact");
    node(
      row,
      "td",
      score === "Quality"
        ? t.quality_score
        : score === "Originality"
          ? percent(t.uniqueness_score)
          : (t.gem_score ?? "—"),
      "compact",
    );
    if (["gems", "quality", "originality"].includes(sort))
      node(name, "small", score + " · " + row.lastChild.textContent, "rank");
    const last = node(row, "td");
    if (t.available) {
      const s = select(
        last,
        choices,
        t.choice || "auto",
        "Album selection for " + t.rel_path,
      );
      s.onchange = async () => {
        s.disabled = true;
        try {
          await choose([t], s.value);
        } catch (e) {
          report(e);
          s.value = t.choice || "auto";
          s.disabled = false;
        }
      };
    }
  }
}
function editor(album, initial = [], smart = false) {
  const savedAlbum = album?.saved;
  const isSmart = smart || savedAlbum?.mode === "smart";
  const content = modal(isSmart ? "Edit smart playlist" : "Edit album");
  const form = node(content, "form", "", "stack");
  const title = node(node(form, "label", "Title"), "input");
  title.value = savedAlbum?.title || album?.title || "";
  title.required = true;
  title.maxLength = 120;
  const desc = node(node(form, "label", "Description"), "textarea");
  desc.value = savedAlbum?.description || album?.concept_blurb || "";
  desc.maxLength = 600;
  if (state.naming && album?.id) {
    node(
      form,
      "small",
      "Suggestions send genre, mood, energy, language and voice labels to the configured provider.",
    );
    button(form, "Suggest a title and description", async () => {
      const proposal = await api("/api/albums/" + album.id + "/suggest", {});
      title.value = proposal.title;
      desc.value = proposal.description;
    });
  }
  const styles = {
    auto: "Generated · automatic",
    jade: "Jade",
    indigo: "Indigo",
    amber: "Amber",
  };
  if (savedAlbum?.cover?.length === 64)
    styles[savedAlbum.cover] = "Saved artwork";
  const cover = select(
    node(form, "label", "Cover"),
    styles,
    savedAlbum?.cover || "auto",
    "Cover style",
  );
  const file = node(node(form, "label", "Or choose a JPEG or PNG"), "input");
  file.type = "file";
  file.accept = "image/png,image/jpeg";
  const order = select(
    node(form, "label", "Order"),
    {
      manual: isSmart ? "Path" : "As listed",
      sequence: "Energy arc and key",
      energy: "Increasing energy",
      tempo: "Increasing tempo",
      gems: "Highest gem score",
    },
    savedAlbum?.ordering || "manual",
    "Track order",
  );
  const tracks = [...initial];
  const rules = { ...(savedAlbum?.filters || filters()) };
  const members = node(form, "div");
  function render() {
    members.replaceChildren();
    if (isSmart) {
      node(
        members,
        "p",
        "Updates on preview. Leave every filter blank for all selected winners.",
      );
      for (const [k, v] of Object.entries({
        q: "Title, artist or path",
        genre: "Genre",
        instrument: "Instrument",
        mood: "Mood",
        language: "Language code",
        voice: "Voice",
      })) {
        const field = node(members, "label", v);
        const input =
          k === "voice"
            ? select(
                field,
                {
                  "": "All voices",
                  instrumental: "Instrumental",
                  vocal: "Vocal",
                  backing_chops: "Backing vocals",
                },
                rules[k],
                v,
              )
            : node(field, "input");
        input.value = rules[k] || "";
        input.oninput = () => (rules[k] = input.value);
      }
      return;
    }
    node(
      members,
      "p",
      "Locked to the listed recordings. Keep them in album selection to publish.",
    );
    if (savedAlbum?.issues?.length)
      node(
        members,
        "p",
        "Saving drops unavailable recordings. Keep or remove excluded tracks before publishing. " +
          savedAlbum.issues.join(", "),
        "mark",
      );
    if (selected.size)
      button(members, "Add selected recordings", () => {
        for (const t of selected.values())
          if (!tracks.some((x) => x.id === t.id)) tracks.push(t);
        render();
      });
    function restoreFocus(index, position) {
      const row = members.querySelectorAll(".track")[index];
      const target = row?.querySelectorAll("button")[position];
      if (target && !target.disabled) target.focus();
      else (row?.querySelector("button:enabled") || title).focus();
    }
    tracks.forEach((t, i) => {
      const row = node(members, "div", "", "track");
      node(row, "span", i + 1 + ". " + label(t), "grow");
      const move = (delta) => {
        tracks.splice(i + delta, 0, tracks.splice(i, 1)[0]);
        order.value = "manual";
        render();
        restoreFocus(i + delta, delta < 0 ? 0 : 1);
      };
      button(row, "Up", () => move(-1)).disabled = !i;
      button(row, "Down", () => move(1)).disabled = i === tracks.length - 1;
      button(row, "Remove", () => {
        tracks.splice(i, 1);
        render();
        restoreFocus(Math.min(i, tracks.length - 1), 2);
      });
    });
  }
  render();
  const save = node(
    form,
    "button",
    isSmart ? "Save playlist" : "Save locked album",
    "primary",
  );
  form.onsubmit = async (e) => {
    e.preventDefault();
    save.disabled = true;
    try {
      const art = file.files.length
        ? (await api("/api/cover", file.files[0])).cover
        : cover.value;
      await api("/api/albums", {
        id: savedAlbum?.id,
        revision: savedAlbum?.revision,
        title: title.value,
        description: desc.value,
        cover: art,
        ordering: order.value,
        mode: isSmart ? "smart" : "locked",
        filters: isSmart ? rules : {},
        members: isSmart ? [] : tracks.map(ref),
      });
      await saved("Saved " + title.value + ".");
    } catch (error) {
      report(error);
    } finally {
      save.disabled = false;
    }
  };
}
function albumList(items) {
  if (!items.length)
    node(
      el("list"),
      "p",
      "Analyze the library or select recordings to create an album.",
      "empty",
    );
  for (const album of items) {
    const item = node(el("list"), "article"),
      row = node(item, "div", "", "album");
    const info = album.saved;
    const image = node(row, "img");
    image.alt = "";
    image.loading = "lazy";
    image.src =
      "/api/cover?" +
      new URLSearchParams({
        title: info?.title || album.title,
        style: info?.cover || "auto",
      });
    const text = node(row, "div", "", "grow");
    node(text, "h2", info?.title || album.title);
    node(
      text,
      "small",
      [
        album.format,
        album.tracks.length +
          (album.tracks.length === 1 ? " track" : " tracks"),
        time(album.total_duration_sec),
      ].join(" · "),
    );
    if (info?.issues.length)
      node(
        text,
        "p",
        "Unavailable or excluded · " + info.issues.join(", "),
        "mark",
      );
    const list = node(item, "div");
    list.hidden = true;
    button(row, "Track list", () => {
      list.hidden = !list.hidden;
    });
    button(row, info ? "Edit" : "Edit & lock", () =>
      editor(album, info?.mode === "locked" ? info.members : album.tracks),
    );
    if (info)
      button(row, info.mode === "smart" ? "Remove" : "Unlock", () => {
        const prompt = modal("Remove saved collection?");
        node(
          prompt,
          "p",
          "This removes the saved definition for " +
            info.title +
            ". Your recordings stay in place.",
        );
        button(prompt, "Remove collection", async () => {
          await api(
            "/api/albums/" + info.id + "/remove?revision=" + info.revision,
            {},
          );
          await saved("Collection removed.");
        });
      });
    node(list, "p", info?.description || album.concept_blurb || "");
    if (!album.tracks.length)
      node(
        list,
        "p",
        "No published tracks. Run a preview and check the selection.",
      );
    for (const t of album.tracks) {
      const r = node(list, "div", "", "track");
      node(r, "span", t.position);
      const details = node(r, "div", "", "grow");
      node(details, "strong", label(t));
      node(details, "small", t.role + " · " + t.transition_note);
      node(r, "span", time(t.duration_sec));
      button(r, "Listen", () => {
        clearPlayer();
        el("inspector").hidden = false;
        el("inspector").replaceChildren();
        node(el("inspector"), "h2", label(t));
        listen(el("inspector"), t, [], report);
        focusPlayer();
        el("inspector").querySelector("audio").play().catch(report);
        button(el("inspector"), "Close player", closePlayer);
      });
    }
  }
}
function pages(total) {
  const bar = el("pages");
  bar.replaceChildren();
  if (total === 0) return;
  function move(delta) {
    offset += delta;
    return load();
  }
  button(bar, "Previous", () => move(-size)).disabled = !offset;
  node(
    bar,
    "small",
    total == null
      ? "Page " + (1 + offset / size)
      : offset + 1 + "–" + Math.min(offset + size, total) + " of " + total,
  );
  button(bar, "Next", () => move(size)).disabled =
    total !== null && offset + size >= total;
}
async function load() {
  const token = ++generation;
  const params = new URLSearchParams({
    ...filters(),
    view,
    sort: el("sort").value,
    offset,
    limit: size,
    paged: true,
  });
  if (family) params.set("family", family);
  const result = await api(
    view === "albums"
      ? "/api/albums"
      : view === "history"
        ? "/api/history?offset=" + offset
        : "/api/tracks?" + params,
  );
  if (token !== generation) return;
  clearPlayer();
  el("list").replaceChildren();
  el("pages").replaceChildren();
  el("actions").replaceChildren();
  el("heading").textContent = titles[view];
  el("filters").hidden = ["albums", "history"].includes(view);
  document
    .querySelectorAll("nav button")
    .forEach((b) =>
      b.setAttribute(
        "aria-current",
        b.dataset.view === view ? "page" : "false",
      ),
    );
  bulk();
  if (view === "albums") {
    albumList(result);
    return;
  }
  if (view === "history") {
    for (const key of ["archived", "missing"])
      button(el("actions"), titles[key], () => navigate(key));
    for (const job of result) {
      const row = node(el("list"), "div", "", "track");
      node(row, "span", job.created + " UTC");
      node(
        row,
        "div",
        job.kind === "publish"
          ? "Portable release"
          : job.kind === "archive"
            ? "Archive · " + job.source
            : "Album export",
        "grow",
      );
      node(row, "strong", job.state + " · " + job.files + " files");
    }
    if (!result.length) node(el("list"), "p", "No journal entries.", "empty");
    pages(result.length === size ? null : offset + result.length);
    return;
  }
  if (family) button(el("actions"), "All families", () => navigate("families"));
  if (!result.items.length) {
    node(
      el("list"),
      "p",
      !state.counts.tracks
        ? "Choose Analyze & preview to scan your library."
        : "No recordings match this view.",
      "empty",
    );
    return;
  }
  table(result.items);
  pages(result.total);
  if (innerWidth > 850) {
    const track = result.items.find((t) => t.available);
    if (track) await inspect(track);
  }
}
function navigate(key, id = null) {
  view = key;
  family = id;
  offset = 0;
  el("filters").reset();
  el("sort").value = sortBy[key] || "title";
  return load();
}
for (const btn of document.querySelectorAll("nav button"))
  btn.onclick = () => navigate(btn.dataset.view).catch(report);
el("filters").onsubmit = (e) => e.preventDefault();
function search() {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    offset = 0;
    load().catch(report);
  }, 250);
}
el("filters").oninput = search;
el("filters").onreset = () => {
  if (document.activeElement?.type === "reset") search();
};
el("more").onclick = () => {
  el("extra").hidden = !el("extra").hidden;
  el("more").setAttribute("aria-expanded", String(!el("extra").hidden));
};
el("smart").onclick = () => editor(null, [], true);
async function refresh() {
  clearTimeout(timer);
  state = await api("/api/status");
  const run = state.run,
    progress = run?.stages?.progress;
  const busy = run?.state === "running";
  el("preset").textContent = state.preset;
  el("counts").textContent =
    state.counts.tracks +
    " recordings · " +
    state.counts.analyzed +
    " analyzed · " +
    state.counts.albums +
    " albums";
  el("notice").textContent = state.recovery_required
    ? "Use recover or undo in the CLI."
    : run?.error ||
      (busy
        ? [
            progress?.stage || "Starting",
            progress?.total && progress.done + " of " + progress.total,
            progress?.path,
          ]
            .filter(Boolean)
            .join(" · ")
        : run?.state === "stale"
          ? "Selection changed. Run a new preview."
          : run?.state === "complete"
            ? "Analysis complete"
            : "Ready for preview");
  el("run").disabled = busy || state.recovery_required;
  if (busy || pending) {
    pending = false;
    timer = setTimeout(() => refresh().catch(report), 1200);
  } else await load();
}
el("run").onclick = async () => {
  el("run").disabled = true;
  try {
    await api("/api/run", {});
    pending = true;
    el("notice").textContent = "Starting preview…";
    timer = setTimeout(() => refresh().catch(report), 600);
  } catch (error) {
    report(error);
    el("run").disabled = false;
  }
};
refresh().catch(report);
