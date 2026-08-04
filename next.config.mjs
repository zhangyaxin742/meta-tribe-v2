/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // localStore resolves the run store from process.cwd(), which made the
  // build infer a workspace root above the repository and trace the whole
  // tree. Pinning the root scopes it to this project.
  //
  // import.meta.dirname is a static property; computing this with
  // path.dirname(fileURLToPath(...)) reads to the tracer as a filesystem
  // operation and re-triggers the same warning from this file.
  outputFileTracingRoot: import.meta.dirname
};

export default nextConfig;
