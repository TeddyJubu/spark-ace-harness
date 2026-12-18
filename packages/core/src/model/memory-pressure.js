import { execFile } from 'node:child_process'

// macOS memory-pressure guard (the mlx-dspark pattern): samples vm_stat and reports warning/critical
// pressure so the host can shed idle model memory before the machine starts swapping.
export function vmStat() {
  return new Promise(resolve => {
    execFile('/usr/bin/vm_stat', { timeout: 3000 }, (error, stdout) => {
      if (error) return resolve(null)
      const pageSize = Number(/page size of (\d+) bytes/.exec(stdout)?.[1] || 16384)
      const pages = name => Number(new RegExp(`${name}:\\s+(\\d+)`).exec(stdout)?.[1] || 0)
      const available = (pages('Pages free') + pages('Pages inactive') + pages('Pages speculative')) * pageSize / 1024 ** 2
      resolve(available)
    })
  })
}

export function createMemoryPressureGuard({ platform = process.platform, intervalMs = 10_000, lowMiB = 400, criticalMiB = 150, sample = vmStat, onPressure = () => {} } = {}) {
  if (platform !== 'darwin') return { start() {}, stop() {} }
  let timer = null, busy = false
  const tick = async () => {
    if (busy) return
    busy = true
    try {
      const freeMiB = await sample()
      if (freeMiB === null) return
      if (freeMiB < criticalMiB) onPressure('critical', freeMiB)
      else if (freeMiB < lowMiB) onPressure('warning', freeMiB)
    } finally { busy = false }
  }
  return {
    start() { if (!timer) { timer = setInterval(() => { void tick() }, intervalMs); timer.unref?.() } },
    stop() { if (timer) { clearInterval(timer); timer = null } },
  }
}
