/**
 * Captures microphone audio and posts fixed-size Int16 frames to the main
 * thread. Runs on the audio thread, so it must not allocate more than needed.
 */
class PcmCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const frameSize = options?.processorOptions?.frameSize || 1600;
    this.frameSize = frameSize;
    this.buffer = new Int16Array(frameSize);
    this.offset = 0;
    this.peak = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channel = input[0];
    if (!channel) return true;

    for (let i = 0; i < channel.length; i += 1) {
      const sample = channel[i] < -1 ? -1 : channel[i] > 1 ? 1 : channel[i];
      const abs = sample < 0 ? -sample : sample;
      if (abs > this.peak) this.peak = abs;
      this.buffer[this.offset] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
      this.offset += 1;
      if (this.offset === this.frameSize) {
        const chunk = this.buffer.buffer.slice(0);
        this.port.postMessage({ type: "pcm", buffer: chunk, peak: this.peak }, [chunk]);
        this.offset = 0;
        this.peak = 0;
      }
    }
    return true;
  }
}

registerProcessor("pcm-capture", PcmCapture);
