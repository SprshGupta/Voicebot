"use strict";
var __awaiter = (this && this.__awaiter) || function (thisArg, _arguments, P, generator) {
    function adopt(value) { return value instanceof P ? value : new P(function (resolve) { resolve(value); }); }
    return new (P || (P = Promise))(function (resolve, reject) {
        function fulfilled(value) { try { step(generator.next(value)); } catch (e) { reject(e); } }
        function rejected(value) { try { step(generator["throw"](value)); } catch (e) { reject(e); } }
        function step(result) { result.done ? resolve(result.value) : adopt(result.value).then(fulfilled, rejected); }
        step((generator = generator.apply(thisArg, _arguments || [])).next());
    });
};
var __importDefault = (this && this.__importDefault) || function (mod) {
    return (mod && mod.__esModule) ? mod : { "default": mod };
};
Object.defineProperty(exports, "__esModule", { value: true });
const ws_1 = __importDefault(require("ws"));
class AudioTester {
    constructor() {
        this.ws = null;
        this.audioReceived = [];
        this.messagesReceived = [];
    }
    connect() {
        return __awaiter(this, void 0, void 0, function* () {
            console.log("Connecting to local server...");
            // Connect to localhost with test headers
            // this.ws = new WebSocket("ws://localhost:5000", {
            //   headers: {
            //     "X-API-KEY":
            //       "gx_4k8n2m9p6r3s7t1v5w8x2y4z6a9b3c7d1e5f8g2h6i0j4k7l1m9n3o6p2q8r5s1t7u4v0w6x9y3z8",
            //     "audiohook-session-id": "test-audio-session-123",
            //     "audiohook-organization-id": "test-org-456",
            //     "audiohook-correlation-id": "test-correlation-789",
            //   },
            // });
            this.ws = new ws_1.default("ws://localhost:8000/intelliconverse/tel:+919111111110", {
                // this.ws = new WebSocket("ws://localhost:7860/genesys", { 
                headers: {
                    "X-API-KEY": "5e884898da28047151d0e56f8dc6292773603d0d6aabbdd62a11ef721d1542d8",
                    "audiohook-session-id": "test-audio-session-123",
                    "audiohook-organization-id": "test-org-456",
                    "audiohook-correlation-id": "test-correlation-789",
                },
            });
            this.ws.on("open", () => {
                console.log("WebSocket connected");
                this.sendOpenMessage();
            });
            this.ws.on("message", (data) => {
                var _a, _b, _c;
                if (typeof data === "string" || data.toString().startsWith("{")) {
                    const message = JSON.parse(data.toString());
                    console.log(`Received message: ${message.type}`);
                    this.messagesReceived.push(message);
                    if (message.type === "opened") {
                        console.log("Connection opened", JSON.stringify(message));
                        console.log("Handshake complete - starting audio test...");
                        setTimeout(() => this.startAudioTest(), 1000);
                    }
                    if (message.type === "event" &&
                        ((_c = (_b = (_a = message.parameters) === null || _a === void 0 ? void 0 : _a.entities) === null || _b === void 0 ? void 0 : _b[0]) === null || _c === void 0 ? void 0 : _c.type) === "transcript") {
                        const transcript = message.parameters.entities[0].data.alternatives[0]
                            .interpretations[0].transcript;
                        console.log(`TRANSCRIPT: "${transcript}"`);
                    }
                }
                else {
                    // Binary audio data
                    this.audioReceived.push(data);
                    console.log(`Received audio: ${data.length} bytes (total: ${this.audioReceived.length} chunks)`);
                }
            });
            this.ws.on("close", () => {
                console.log("Connection closed");
                this.printResults();
            });
            this.ws.on("error", (error) => {
                console.log("Error:", error.message);
            });
        });
    }
    sendOpenMessage() {
        var _a;
        const openMsg = {
            id: "test-audio-session-123",
            version: "2",
            seq: 1,
            serverseq: 0,
            type: "open",
            parameters: {
                conversationId: "test-audio-conversation-456",
                media: [
                    {
                        format: "PCMU",
                        rate: 8000,
                        channels: ["customer", "agent"],
                    },
                ],
                inputVariables: {
                    systemPrompt: "You are a test assistant. Say hello and ask how you can help.",
                },
            },
        };
        console.log("Sending open message...");
        (_a = this.ws) === null || _a === void 0 ? void 0 : _a.send(JSON.stringify(openMsg));
    }
    startAudioTest() {
        console.log("Starting audio stream test...");
        // Generate test audio: alternating patterns to simulate speech
        const testDuration = 3000; // 3 seconds
        const chunkSize = 160; // 20ms chunks at 8kHz
        const chunksPerSecond = 50; // 1000ms / 20ms
        const totalChunks = (testDuration / 1000) * chunksPerSecond;
        let chunksSent = 0;
        const audioInterval = setInterval(() => {
            var _a;
            if (chunksSent >= totalChunks) {
                clearInterval(audioInterval);
                console.log("Audio stream complete");
                setTimeout(() => {
                    var _a;
                    console.log("Closing connection...");
                    (_a = this.ws) === null || _a === void 0 ? void 0 : _a.close();
                }, 2000);
                return;
            }
            // Create test audio pattern (simulates varying audio levels)
            const audioChunk = Buffer.alloc(chunkSize);
            for (let i = 0; i < chunkSize; i++) {
                // Create sine wave pattern in PCMU format
                const sample = Math.sin((chunksSent * chunkSize + i) * 0.1) * 50 + 128;
                audioChunk[i] = Math.floor(sample);
            }
            (_a = this.ws) === null || _a === void 0 ? void 0 : _a.send(audioChunk);
            chunksSent++;
            if (chunksSent % 50 === 0) {
                // Every second
                console.log(`Sent ${chunksSent}/${totalChunks} audio chunks`);
            }
        }, 20); // 20ms intervals
    }
    printResults() {
        console.log("\nTEST RESULTS:");
        console.log("================");
        console.log(`Messages received: ${this.messagesReceived.length}`);
        console.log(`Audio chunks received: ${this.audioReceived.length}`);
        const totalAudioBytes = this.audioReceived.reduce((sum, chunk) => sum + chunk.length, 0);
        console.log(`Total audio data: ${totalAudioBytes} bytes`);
        console.log("\nMessage types received:");
        this.messagesReceived.forEach((msg) => {
            console.log(`- ${msg.type}`);
        });
        console.log("\nSUCCESS CRITERIA:");
        console.log(`WebSocket connection: ${this.messagesReceived.length > 0 ? "PASS" : "FAIL"}`);
        console.log(`Handshake (opened): ${this.messagesReceived.some((m) => m.type === "opened") ? "PASS" : "FAIL"}`);
        console.log(`UltraVox audio output: ${this.audioReceived.length > 0 ? "PASS" : "FAIL"}`);
        console.log(`Bidirectional audio: ${totalAudioBytes > 1000 ? "PASS" : "FAIL"}`);
        const hasTranscripts = this.messagesReceived.some((m) => { var _a, _b, _c; return m.type === "event" && ((_c = (_b = (_a = m.parameters) === null || _a === void 0 ? void 0 : _a.entities) === null || _b === void 0 ? void 0 : _b[0]) === null || _c === void 0 ? void 0 : _c.type) === "transcript"; });
        console.log(`Speech processing: ${hasTranscripts ? "PASS" : "FAIL"}`);
    }
}
// Run the test
console.log("Starting Audio Connector Test");
console.log("================================");
const tester = new AudioTester();
tester.connect();
// Auto-exit after 30 seconds
setTimeout(() => {
    console.log("\nTest timeout - closing...");
    process.exit(0);
}, 30000);
