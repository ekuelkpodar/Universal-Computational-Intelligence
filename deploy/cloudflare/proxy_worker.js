// Forwards app.<domain> to the UCIP server running on a Hugging Face Space (__UPSTREAM__ is filled in by
// scripts/deploy_cloudflare.py). The UCIP server does its own authentication (UCIP_API_KEYS); this Worker
// only relays requests, keeps streaming (SSE) responses streaming and adds security headers.
const UPSTREAM = "__UPSTREAM__";

export default {
  async fetch(request) {
    const url = new URL(request.url);
    const target = new URL(url.pathname + url.search, UPSTREAM);
    const headers = new Headers(request.headers);
    headers.delete("host");
    headers.set("x-forwarded-host", url.host);
    headers.set("x-forwarded-proto", "https");
    const init = { method: request.method, headers, redirect: "manual" };
    if (!["GET", "HEAD"].includes(request.method)) init.body = request.body;
    let resp;
    try {
      resp = await fetch(target, init);
    } catch (e) {
      return new Response("The UCIP server is starting or unavailable. Try again in a minute.", { status: 502 });
    }
    const out = new Response(resp.body, resp);
    const loc = out.headers.get("location");
    if (loc && loc.startsWith(UPSTREAM)) out.headers.set("location", loc.replace(UPSTREAM, url.origin));
    out.headers.set("X-Content-Type-Options", "nosniff");
    out.headers.set("Referrer-Policy", "strict-origin-when-cross-origin");
    out.headers.set("Strict-Transport-Security", "max-age=31536000");
    out.headers.delete("x-frame-options");
    out.headers.set("Content-Security-Policy", "frame-ancestors 'none'");
    return out;
  },
};
