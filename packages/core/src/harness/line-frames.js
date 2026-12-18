export const MAX_PROTOCOL_FRAME_BYTES = 8 * 1024 * 1024

// JSONL framing is LF-only. Count the encoded bytes of one record, excluding
// LF and an optional final CR, before decoding UTF-8 or parsing its payload.
export class LineFrames {
  constructor({ maxBytes = MAX_PROTOCOL_FRAME_BYTES, errorMessage = '内核事件超过长度限制' } = {}) {
    if (!Number.isSafeInteger(maxBytes) || maxBytes < 1) throw new Error('协议帧上限无效')
    this.maxBytes = maxBytes
    this.errorMessage = errorMessage
    this.buffer = null
    this.length = 0
  }
  check(length, lastByte) {
    const payloadBytes = length - (lastByte === 13 ? 1 : 0)
    if (payloadBytes > this.maxBytes) throw new Error(`${this.errorMessage}（${payloadBytes} 字节，上限 ${this.maxBytes} 字节）`)
  }
  get pendingBytes() { return this.length - (this.buffer?.[this.length - 1] === 13 ? 1 : 0) }
  append(bytes) {
    if (!bytes.length) return
    const length = this.length + bytes.length
    this.check(length, bytes.at(-1))
    if (!this.buffer || this.buffer.length < length) {
      const buffer = Buffer.allocUnsafe(Math.min(this.maxBytes + 1, Math.max(length, (this.buffer?.length || 2048) * 2)))
      if (this.length) this.buffer.copy(buffer, 0, 0, this.length)
      this.buffer = buffer
    }
    bytes.copy(this.buffer, this.length)
    this.length = length
  }
  takeRemainder() {
    const bytes = this.buffer?.subarray(0, this.length) || Buffer.alloc(0)
    // Published records must not be overwritten when the next chunk arrives.
    this.buffer = null
    this.length = 0
    return bytes
  }
  *push(chunk) {
    const bytes = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)
    let start = 0, index
    while ((index = bytes.indexOf(10, start)) !== -1) {
      const part = bytes.subarray(start, index)
      if (this.length) { this.append(part); yield this.takeRemainder() }
      else { this.check(part.length, part.at(-1)); yield part }
      start = index + 1
    }
    this.append(bytes.subarray(start))
  }
}
