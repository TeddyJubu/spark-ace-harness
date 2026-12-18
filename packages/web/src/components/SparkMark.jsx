/** The SparkACEHarness monogram: dual harness brackets interlocked around a cyan spark core. */
export function SparkMark({ size = 24, className }) {
  return (
    <svg className={className} width={size} height={size} viewBox="0 0 64 64" fill="none" aria-hidden="true">
      <path d="M49 8 L49 20 L41 20 L41 16.5 L25.2 16.5 L17.5 27.5 L31 41 L20.5 41 L7 27.5 L20.5 8 Z" fill="#1652D8" />
      <path d="M19.75 23 L26.25 23 L44.25 41 L37.75 41 Z" fill="#3DC8F9" />
      <path d="M15 56 L15 44 L23 44 L23 47.5 L38.8 47.5 L46.5 36.5 L33 23 L43.5 23 L57 36.5 L43.5 56 Z" fill="#006EFF" />
    </svg>
  )
}
