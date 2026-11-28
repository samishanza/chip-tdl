// Vercel Routing Middleware: HTTP Basic Auth in front of every path, including the data files.
// Credentials come from the project's environment (SITE_USER, SITE_PASSWORD); nothing secret is in the repo.
export const config = { matcher: "/:path*" };

function same(a, b) {
  if (a.length !== b.length) return false;
  let d = 0;
  for (let i = 0; i < a.length; i++) d |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return d === 0;
}

export default function middleware(request) {
  const user = process.env.SITE_USER, pass = process.env.SITE_PASSWORD;
  const deny = new Response("Authentication required", {
    status: 401, headers: { "WWW-Authenticate": 'Basic realm="chip-tdl", charset="UTF-8"', "Cache-Control": "no-store" },
  });
  if (!user || !pass) return deny; // fail closed if the env is missing
  const h = request.headers.get("authorization") || "";
  if (!h.startsWith("Basic ")) return deny;
  let got;
  try { got = atob(h.slice(6)); } catch { return deny; }
  const i = got.indexOf(":");
  if (i < 0 || !same(got.slice(0, i), user) || !same(got.slice(i + 1), pass)) return deny;
  // returning nothing lets the request continue to the static file
}
