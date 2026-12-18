// An async-iterable queue: producers push events, one consumer iterates until end().
export class AsyncQueue {
  constructor() { this.items = []; this.waiting = null; this.ended = false }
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
    return { next: () => this.items.length ? Promise.resolve({ value: this.items.shift(), done: false })
      : this.ended ? Promise.resolve({ value: undefined, done: true })
      : new Promise(resolve => { this.waiting = resolve }) }
  }
}
