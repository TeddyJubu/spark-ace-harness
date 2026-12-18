// An async-iterable queue: producers push events, one consumer iterates until end().
// A head index avoids O(N) shifts; return() lets an early break end the queue and free buffered items.
export class AsyncQueue {
  constructor() { this.items = []; this.head = 0; this.waiting = null; this.ended = false }
  push(item) {
    if (this.ended) return
    if (this.waiting) { const resolve = this.waiting; this.waiting = null; resolve({ value: item, done: false }) }
    else this.items.push(item)
  }
  end() {
    this.ended = true
    if (this.waiting) { const resolve = this.waiting; this.waiting = null; resolve({ value: undefined, done: true }) }
  }
  [Symbol.asyncIterator]() {
    const next = () => {
      if (this.head < this.items.length) {
        const value = this.items[this.head]
        this.items[this.head] = undefined
        this.head++
        if (this.head > 64 && this.head * 2 > this.items.length) { this.items = this.items.slice(this.head); this.head = 0 }
        return Promise.resolve({ value, done: false })
      }
      return this.ended ? Promise.resolve({ value: undefined, done: true }) : new Promise(resolve => { this.waiting = resolve })
    }
    const queue = this
    return { next, return() { queue.end(); return Promise.resolve({ value: undefined, done: true }) } }
  }
}
