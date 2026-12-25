/* Runs a page inside Claude's chat (MCP Apps, protocol 2026-01-26): greets the host, takes the tool result, loads the film in
   parts through the tool only this page may call, then starts the room or the data page. No library and no network of its own. */
(() => {
const KIND = "@@kind@@", box = document.querySelector("." + KIND), note = document.getElementById("note"), waiting = new Map();
let n = 0, draft = null, begun = false;
const send = m => parent.postMessage({ jsonrpc: "2.0", ...m }, "*");
const ask = (method, params) => new Promise((ok, no) => { waiting.set(++n, [ok, no]); send({ id: n, method, params }); });
const tell = (method, params) => send({ method, params });
const size = () => tell("ui/notifications/size-changed", { height: Math.ceil(document.body.getBoundingClientRect().height) });
const say = text => { note.textContent = text; note.hidden = false; box.hidden = true; };
const parsed = r => { try { return JSON.parse(r.content.find(c => c.type === "text").text); } catch { return {}; } };
const part = i => ask("tools/call", { name: "get_room_data", arguments: { draft_id: draft, part: i } }).then(parsed);
const picture = src => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src; });
const late = (p, ms) => Promise.race([p, new Promise((_, no) => setTimeout(() => no(new Error("late")), ms))]);

async function film(room) {
  try {
    if (!room.film?.parts) throw new Error("no film");
    let data = "";
    for (let i = 1; i <= room.film.parts; i += 3) {  /* three at a time: the server takes four calls at once from one user */
      const some = await Promise.all([i, i + 1, i + 2].filter(k => k <= room.film.parts).map(k => late(part(k), 20000)));
      if (some.some(g => g.status !== "done")) throw new Error("no film");
      data += some.map(g => g.data).join("");
    }
    return await picture("data:image/jpeg;base64," + data);
  } catch {  /* the review also works without its pictures */
    const c = document.createElement("canvas"), g = c.getContext("2d");
    c.width = 300; c.height = 268; g.fillStyle = "#0d0e10"; g.fillRect(0, 0, 300, 268);
    g.fillStyle = "#b3b6bd"; g.font = "600 17px system-ui,sans-serif"; g.textAlign = "center"; g.fillText("No pictures of this video", 150, 140);
    room.film = { cols: 1, rows: 1, per_second: 0 };
    return picture(c.toDataURL());
  }
}
async function start(result) {
  if (begun) return;
  begun = true;
  const answer = parsed(result);
  draft = answer.draft_id ?? draft;
  let room = result.structuredContent?.room;
  if (!room && answer.status === "done") room = await late(part(0), 20000).then(r => r.room, () => null);
  if (!room) return say(answer.status === "offline" ? "YouTube Short Copilot is offline right now." : "There is no swarm review to show for this draft.");
  const pictures = await film(room);
  note.hidden = true; box.hidden = false;
  KIND === "room" ? swarmRoom(box, room, pictures) : swarmReport(box, room, pictures);
  size();
}
addEventListener("message", e => {
  const m = e.data;
  if (e.source !== parent || !m || m.jsonrpc !== "2.0") return;
  if (m.method === undefined) { const w = waiting.get(m.id); if (w) { waiting.delete(m.id); m.error ? w[1](m.error) : w[0](m.result); } return; }
  if (m.method === "ui/notifications/tool-input") draft = m.params?.arguments?.draft_id ?? draft;
  else if (m.method === "ui/notifications/tool-result") start(m.params ?? {});
  else if (m.method === "ui/notifications/tool-cancelled") say("The review was stopped.");
  else if (m.id !== undefined) send(m.method === "ping" || m.method === "ui/resource-teardown" ? { id: m.id, result: {} } : { id: m.id, error: { code: -32601, message: "Method not found" } });
});
ask("ui/initialize", { protocolVersion: "2026-01-26", appInfo: { name: "youtube-short-copilot", version: "1.0.0" }, appCapabilities: { availableDisplayModes: ["inline"] } })
  .then(() => { tell("ui/notifications/initialized", {}); new ResizeObserver(size).observe(document.body); size(); });
})();
