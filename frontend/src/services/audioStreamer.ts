/**
 * Real-Time Microphone Audio Capture and WebSocket Streamer.
 * Uses Web Audio API to capture raw microphone input, downsample to 16 kHz,
 * and stream audio chunks to the backend WebSocket server.
 */

export interface LiveStreamCallback {
  (data: any): void;
}

export class AudioStreamManager {
  private socket: WebSocket | null = null;
  private audioContext: AudioContext | null = null;
  private mediaStream: MediaStream | null = null;
  private processorNode: ScriptProcessorNode | null = null;
  private isStreaming: boolean = false;
  private onDataCallback: LiveStreamCallback | null = null;
  private onErrorCallback: ((err: string) => void) | null = null;

  constructor() {}

  public isRunning(): boolean {
    return this.isStreaming;
  }

  public async start(onData: LiveStreamCallback, onError: (err: string) => void): Promise<void> {
    if (this.isStreaming) return;
    this.onDataCallback = onData;
    this.onErrorCallback = onError;

    // Connect WebSocket
    const wsProto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${wsProto}//${window.location.host}/ws/audio-stream`;

    try {
      this.socket = new WebSocket(wsUrl);
      this.socket.binaryType = 'arraybuffer';

      this.socket.onopen = () => {
        console.log('[WebSocket] Connected to Real-Time Voice Detection Engine');
      };

      this.socket.onmessage = (event) => {
        try {
          const parsed = JSON.parse(event.data);
          if (this.onDataCallback) {
            this.onDataCallback(parsed);
          }
        } catch (e) {
          console.error('[WebSocket] Parsing error', e);
        }
      };

      this.socket.onerror = (e) => {
        console.error('[WebSocket] Connection error', e);
        if (this.onErrorCallback) this.onErrorCallback('WebSocket connection error.');
      };

      this.socket.onclose = () => {
        console.log('[WebSocket] Connection closed');
      };

      // Request microphone permission
      this.mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          sampleRate: 16000,
          echoCancellation: true,
          noiseSuppression: false,
          autoGainControl: true,
        },
      });

      this.audioContext = new (window.AudioContext || (window as any).webkitAudioContext)({
        sampleRate: 16000,
      });

      const source = this.audioContext.createMediaStreamSource(this.mediaStream);
      // 4096 buffer size at 16kHz is ~256ms chunk
      this.processorNode = this.audioContext.createScriptProcessor(4096, 1, 1);

      this.processorNode.onaudioprocess = (e) => {
        if (!this.isStreaming || !this.socket || this.socket.readyState !== WebSocket.OPEN) return;

        const inputData = e.inputBuffer.getChannelData(0);
        // Float32 Array buffer
        const buffer = inputData.buffer;
        this.socket.send(buffer);
      };

      source.connect(this.processorNode);
      this.processorNode.connect(this.audioContext.destination);
      this.isStreaming = true;
    } catch (err: any) {
      this.stop();
      if (this.onErrorCallback) {
        this.onErrorCallback(err.message || 'Microphone access denied or audio initialization failed.');
      }
      throw err;
    }
  }

  public stop(): void {
    this.isStreaming = false;

    if (this.processorNode) {
      try {
        this.processorNode.disconnect();
      } catch (e) {}
      this.processorNode = null;
    }

    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach((track) => track.stop());
      this.mediaStream = null;
    }

    if (this.audioContext) {
      try {
        this.audioContext.close();
      } catch (e) {}
      this.audioContext = null;
    }

    if (this.socket) {
      try {
        this.socket.close();
      } catch (e) {}
      this.socket = null;
    }
  }
}

export const audioStreamManager = new AudioStreamManager();
