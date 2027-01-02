// The page behind a shared link and its QR code: the model in 3D and, with the AR button, in the room in its real size.
// Android: AR runs inside this page (WebXR in Chrome). It does not hand over to Google's Scene Viewer, a separate app
// that crashes on many phones (github.com/google-ar/arcore-android-sdk/issues/1797): that one is only the last resort.
// iPhone: browsers have no AR of their own, so the page opens Apple's Quick Look. No app of ours and no account. ?m= is a public link's number, ?v= a signed link from the app (backend app/ar.py).
(function () {
  const { el, C, ORBIT } = S;
  const root = document.getElementById("root");
  const q = new URLSearchParams(location.search);
  const slug = q.get("m") || "", signed = q.get("v") || "";
  const base = /^[\w-]{1,32}$/.test(slug) ? `/s/${slug}` : /^\w+\/\d+\/\d+\/\w+$/.test(signed) ? `/ar/${signed}` : null;

  // The phone is told from its name, and the button never waits for the browser to say whether it "can do AR": that
  // answer may come late or never, and the button stayed disabled on phones with working AR.
  const ua = navigator.userAgent, fingers = navigator.maxTouchPoints;
  const ios = /iPad|iPhone|iPod/.test(ua) || (navigator.platform === "MacIntel" && fingers > 1);
  const android = !ios && (/android/i.test(ua) || (/linux/i.test(ua) && fingers > 0)); // "desktop site" hides the word Android
  const NO_AR = "#no-ar"; // Android comes back here when the phone has no Scene Viewer
  const ARCORE = "https://play.google.com/store/apps/details?id=com.google.ar.core";

  function fail(text, again) {
    root.replaceChildren(el("div", { class: "ar-wait" },
      el("a", { href: "index.html", class: "brand" }, el("span", { class: "logo orbit", html: ORBIT }), C.appName),
      el("p", {}, text),
      again ? el("button", { class: "btn btn-secondary", type: "button", onclick: () => location.reload() }, "Опитай отново") : null));
  }

  async function load() {
    if (!base) return fail("Линкът не е пълен. Сканирайте QR кода отново.");
    let info;
    try {
      const res = await fetch(`${C.apiUrl}${base}/info`);
      if (res.status === 404) return fail("Този модел вече не е споделен или линкът е изтекъл.");
      if (!res.ok) throw new Error(res.status);
      info = await res.json();
    } catch {
      return fail("Няма връзка със сървъра. Проверете интернета и опитайте отново.", true);
    }
    show(info);
  }

  function show(info) {
    const title = info.title || (q.get("t") || "").slice(0, 100) || "3D модел";
    document.title = `${title} · ${C.appName}`;
    const mm = (n) => n.toLocaleString("bg-BG", { maximumFractionDigits: n < 10 ? 1 : 0 });
    const size = info.size_mm.map(mm).join(" × ") + " мм";

    const wait = el("div", { class: "ar-wait" }, el("div", { class: "spinner" }), el("p", {}, "Зареждане на модела…"));
    const mv = el("model-viewer", {
      src: `${C.apiUrl}${base}/view.glb`, alt: title, "camera-controls": true, "touch-action": "none", "auto-rotate": true,
      "rotation-per-second": "18deg", "interaction-prompt": "none", "camera-orbit": "30deg 70deg auto",
      "environment-image": "legacy", "tone-mapping": "aces", exposure: "0.6", "shadow-intensity": "1", "shadow-softness": "0.8",
      ...(android ? { ar: true, "ar-modes": "webxr", "ar-placement": "floor" } : {}),
    }, android ? [ // shown over the camera (style: ar.css)
      el("span", { slot: "ar-button" }),
      el("p", { class: "ar-tip find" }, "Насочете телефона към пода или масата и го движете бавно."),
      el("p", { class: "ar-tip placed" }, `Реален размер: ${size}. Местете с един пръст, завъртайте и уголемявайте с два.`)] : null);
    const msg = el("p", { class: "ar-msg", role: "status" });
    const go = el("button", { class: "btn btn-primary ar-go", type: "button" }, "AR");
    mv.addEventListener("load", () => wait.remove());
    mv.addEventListener("error", (e) => {
      if (e.detail && e.detail.type === "webglcontextlost") return;
      wait.replaceChildren(el("p", {}, "Моделът не можа да се зареди. Проверете интернета и отворете страницата отново."));
      if (!wait.isConnected) stage.append(wait);
    });

    if (android) webAR(mv, go, msg, title);
    else if (ios) quickLook(mv, go, msg);
    else {
      go.classList.add("hidden");
      msg.textContent = "AR работи на телефон: сканирайте QR кода с камерата му или отворете този линк там.";
    }
    if (android) {
      addEventListener("hashchange", () => noSceneViewer(msg));
      noSceneViewer(msg);
    }

    const stage = el("div", { class: "ar-stage" },
      el("a", { href: "index.html", class: "brand ar-brand" }, el("span", { class: "logo orbit", html: ORBIT }), C.appName), mv, wait);
    root.replaceChildren(stage, el("section", { class: "ar-panel" }, el("div", {},
      el("div", {}, el("h1", {}, title),
        el("div", { class: "ar-meta" }, el("span", { class: "mono" }, size), info.author ? el("span", {}, `от ${info.author}`) : null)),
      go, msg)));
  }

  // AR in the page. Everything the browser must answer first is asked when the page opens, because AR may start only
  // straight from a tap; a slow answer makes the tap wait a little, it never leaves the button dead.
  function webAR(mv, go, msg, title) {
    const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));
    let can = null, error = null, failed = false, busy = false;
    const asked = navigator.xr
      ? navigator.xr.isSessionSupported("immersive-ar").then((yes) => { can = yes; }, (e) => { can = false; error = e; })
      : Promise.resolve().then(() => { can = false; });
    if (navigator.xr && navigator.xr.requestSession) { // keep the reason of a failed start: model-viewer only logs it
      const request = navigator.xr.requestSession.bind(navigator.xr);
      navigator.xr.requestSession = (...a) => request(...a).catch((e) => { error = e; throw e; });
    }

    go.onclick = async () => {
      if (busy) return;
      busy = true;
      try { await start(); } finally { busy = false; }
    };
    async function start() {
      if (failed) return location.reload(); // model-viewer does not try twice on one page
      if (!mv.loaded) { msg.textContent = "Моделът още се зарежда. Натиснете AR след малко."; return; }
      msg.textContent = can === null ? "Проверка на телефона…" : "";
      if (can === null) await Promise.race([asked, wait(3000)]);
      if (can === false) return cannot(mv, msg, title, error);
      for (let i = 0; can && !mv.canActivateAR && i < 10; i++) await wait(100);
      if (!mv.canActivateAR) { msg.textContent = "Телефонът още се подготвя за AR. Натиснете AR пак след малко."; return; }
      msg.textContent = "";
      await mv.activateAR();
    }
    mv.addEventListener("ar-status", (e) => {
      if (e.detail.status !== "failed") return;
      failed = true;
      cannot(mv, msg, title, error);
    });
  }

  // Says what is missing and what to do about it. The error's name is for a screenshot sent to us.
  function cannot(mv, msg, title, error) {
    const link = (text, href) => el("a", { class: "btn btn-secondary btn-sm", href }, text);
    const name = error && error.name ? ` (${error.name})` : "";
    const google = el("button", { class: "btn btn-secondary btn-sm", type: "button", onclick: () => openSceneViewer(title, msg) }, "Опитай с Google");
    let text, actions;
    if (!navigator.xr) {
      text = "Този браузър не може да показва AR. Отворете страницата в Chrome.";
      actions = [link("Отвори в Chrome", `intent://${location.host}${location.pathname}${location.search}#Intent;scheme=https;package=com.android.chrome;end`)];
    } else if (error && error.name === "NotAllowedError") {
      text = "AR иска достъп до камерата. Разрешете го за тази страница и натиснете AR отново.";
      actions = [];
    } else {
      text = `AR не тръгна${name}. Инсталирайте или обновете „Услуги на Google Play за AR“ и опитайте пак.`;
      actions = [link("Към Google Play", ARCORE), google];
    }
    msg.replaceChildren(text, actions.length ? el("span", { class: "ar-actions" }, actions) : "");
  }

  // The last resort, opened the way Google's own web component does it (through the Google app; the same address with
  // package=com.google.ar.core opened and closed on a Moto G30 without ever asking for the model). model.glb, not
  // view.glb: in the room a scan shows its photo colours as they are.
  function openSceneViewer(title, msg) {
    msg.textContent = "";
    const back = location.href.split("#")[0] + NO_AR;
    const params = new URLSearchParams({ file: `${C.apiUrl}${base}/model.glb`, mode: "ar_preferred", resizable: "false", disable_occlusion: "true", title: title.slice(0, 60) });
    location.href = `intent://arvr.google.com/scene-viewer/1.2?${params.toString().replace(/\+/g, "%20")}#Intent;scheme=https;` +
      `package=com.google.android.googlequicksearchbox;action=android.intent.action.VIEW;S.browser_fallback_url=${encodeURIComponent(back)};end;`;
  }

  function noSceneViewer(msg) {
    if (location.hash !== NO_AR) return;
    history.replaceState(null, "", location.pathname + location.search);
    msg.replaceChildren("AR не се отвори. Инсталирайте или обновете ",
      el("a", { href: ARCORE, target: "_blank", rel: "noopener" }, "„Услуги на Google Play за AR“"), " и опитайте пак.");
  }

  // Quick Look opens only straight from a tap, so its file (USDZ, made here from the GLB) is ready before the tap.
  function quickLook(mv, go, msg) {
    let usdz = null, making = null, wanted = false;
    const make = () => (making ||= (async () => {
      if (!mv.loaded) await new Promise((ok) => mv.addEventListener("load", ok, { once: true }));
      usdz = await mv.prepareUSDZ();
      if (wanted) { go.textContent = "AR"; msg.textContent = "Готово. Натиснете AR."; }
    })().catch(() => { making = null; if (wanted) { go.textContent = "AR"; msg.textContent = "Моделът не можа да се подготви за AR. Опитайте отново."; } }));
    mv.addEventListener("load", make, { once: true });
    go.onclick = () => {
      if (!usdz) {
        wanted = true;
        msg.textContent = "Подготвяне за AR…";
        return make();
      }
      const a = document.createElement("a");
      const known = a.relList && a.relList.supports && a.relList.supports("ar");
      if (!known && !/CriOS|EdgiOS|FxiOS|DuckDuckGo/.test(ua)) {
        msg.textContent = "Този браузър не отваря AR. Отворете страницата в Safari.";
        return;
      }
      msg.textContent = "";
      a.rel = "ar";
      a.href = usdz + "#allowsContentScaling=0"; // real size only
      a.download = "model.usdz";
      a.append(document.createElement("img")); // Quick Look wants a picture as the link's only child
      a.style.display = "none";
      document.body.append(a);
      a.click();
      a.remove();
    };
  }

  load();
})();
