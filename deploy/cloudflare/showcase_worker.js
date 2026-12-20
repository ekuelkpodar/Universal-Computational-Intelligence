// Serves the static showcase in site/ from a Cloudflare Worker. scripts/deploy_cloudflare.py
// uploads this file with every file of site/ as a module (HTML as text, images as binary
// data) and a generated entry module that imports them statically and calls serve().

const SECURITY = {
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "strict-origin-when-cross-origin",
  "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
  "Strict-Transport-Security": "max-age=31536000",
  "Content-Security-Policy":
    "default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
};
const TYPES = { html: "text/html; charset=utf-8", png: "image/png", txt: "text/plain; charset=utf-8", xml: "application/xml" };

export function serve(files, request) {
  {
    const url = new URL(request.url);
    if (url.hostname.startsWith("www.")) {
      url.hostname = url.hostname.slice(4);
      return Response.redirect(url.toString(), 301);
    }
    if (request.method !== "GET" && request.method !== "HEAD") return new Response("Method not allowed", { status: 405 });
    let path = url.pathname === "/" ? "/index.html" : url.pathname;
    const body = files[path];
    if (body === undefined) return new Response("Not found", { status: 404, headers: { "Content-Type": TYPES.txt, ...SECURITY } });
    const ext = path.split(".").pop();
    return new Response(request.method === "HEAD" ? null : body, {
      headers: {
        "Content-Type": TYPES[ext] || "application/octet-stream",
        "Cache-Control": ext === "html" ? "public, max-age=300" : "public, max-age=86400",
        ...SECURITY,
      },
    });
  }
}
