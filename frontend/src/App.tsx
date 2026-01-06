import React, { useState, useRef, useEffect } from 'react';
import { Camera, Mic, MicOff, Video, VideoOff, MessageSquare, Activity, X, AlertCircle, Wifi, WifiOff } from 'lucide-react';

// Types
interface Message {
  id: number;
  role: 'user' | 'assistant' | 'system';
  text: string;
  timestamp: Date;
}

interface PoseData {
  pose: string;
  confidence: number;
  errors?: string[];
  joint_angles?: Record<string, number>;
  landmarks_detected?: boolean;
}

interface ServerMessage {
  type: 'system' | 'pose_feedback' | 'gemini_message' | 'user_message' | 'pong';
  text?: string;
  data?: PoseData;
  complete?: boolean;
}

interface VideoFrameMessage {
  type: 'video_frame';
  image: string;
}

interface SpeechTextMessage {
  type: 'speech_text';
  text: string;
}

type ConnectionStatus = 'disconnected' | 'connecting' | 'connected' | 'error';

// Extend Window for webkit speech recognition
declare global {
  interface Window {
    webkitSpeechRecognition: any;
  }
}

const YogaCoachApp: React.FC = () => {
  const [isConnected, setIsConnected] = useState<boolean>(false);
  const [isVideoActive, setIsVideoActive] = useState<boolean>(false);
  const [isAudioActive, setIsAudioActive] = useState<boolean>(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [currentPose, setCurrentPose] = useState<string | null>(null);
  const [poseConfidence, setPoseConfidence] = useState<number>(0);
  const [sessionId] = useState<string>(() => crypto.randomUUID());
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>('disconnected');
  const [error, setError] = useState<string | null>(null);
  
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recognitionRef = useRef<any>(null);
  const frameIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  // Auto-scroll messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      disconnectAll();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const connectWebSocket = (): void => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    const wsUrl = `ws://localhost:8000/ws/coach/${sessionId}`;
    setConnectionStatus('connecting');
    setError(null);

    try {
      const ws = new WebSocket(wsUrl);
      
      ws.onopen = () => {
        console.log('WebSocket connected');
        setIsConnected(true);
        setConnectionStatus('connected');
        setError(null);
      };

      ws.onmessage = (event: MessageEvent) => {
        try {
          const data: ServerMessage = JSON.parse(event.data);
          handleServerMessage(data);
        } catch (err) {
          console.error('Error parsing message:', err);
        }
      };

      ws.onerror = (error: Event) => {
        console.error('WebSocket error:', error);
        setError('Connection error. Please check if backend is running.');
        setConnectionStatus('error');
      };

      ws.onclose = () => {
        console.log('WebSocket closed');
        setIsConnected(false);
        setConnectionStatus('disconnected');
        
        // Auto-reconnect after 3 seconds if video was active
        if (isVideoActive) {
          setTimeout(() => {
            if (wsRef.current?.readyState !== WebSocket.OPEN) {
              connectWebSocket();
            }
          }, 3000);
        }
      };

      wsRef.current = ws;
    } catch (err) {
      console.error('Error creating WebSocket:', err);
      setError('Failed to connect. Is the backend running on localhost:8000?');
      setConnectionStatus('error');
    }
  };

  const handleServerMessage = (data: ServerMessage): void => {
    console.log('Received:', data);

    switch (data.type) {
      case 'system':
        if (data.text) addMessage('system', data.text);
        break;

      case 'pose_feedback':
        if (data.data) {
          setCurrentPose(data.data.pose);
          setPoseConfidence(data.data.confidence);
        }
        break;

      case 'gemini_message':
        if (data.complete && data.text) {
          addMessage('assistant', data.text);
        }
        break;

      case 'user_message':
        if (data.text) addMessage('user', data.text);
        break;

      case 'pong':
        // Keep-alive response
        break;

      default:
        console.log('Unknown message type:', (data as any).type);
    }
  };

  const addMessage = (role: Message['role'], text: string): void => {
    setMessages(prev => [...prev, {
      id: Date.now() + Math.random(),
      role,
      text,
      timestamp: new Date()
    }]);
  };

  const startVideo = async (): Promise<void> => {
    if (isVideoActive) return;

    try {
      // Connect WebSocket first
      if (!isConnected) {
        connectWebSocket();
        // Wait a bit for connection
        await new Promise(resolve => setTimeout(resolve, 1000));
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user'
        },
        audio: false
      });

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        streamRef.current = stream;
        setIsVideoActive(true);
        setError(null);

        // Start sending frames
        frameIntervalRef.current = setInterval(() => {
          sendVideoFrame();
        }, 100); // 10 FPS
      }
    } catch (err) {
      console.error('Error starting video:', err);
      setError('Camera access denied. Please allow camera access and refresh.');
    }
  };

  const stopVideo = (): void => {
    if (frameIntervalRef.current) {
      clearInterval(frameIntervalRef.current);
      frameIntervalRef.current = null;
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    setIsVideoActive(false);
    setCurrentPose(null);
    setPoseConfidence(0);
  };

  const sendVideoFrame = (): void => {
    if (!videoRef.current || !canvasRef.current || !wsRef.current) return;
    if (wsRef.current.readyState !== WebSocket.OPEN) return;

    const video = videoRef.current;
    const canvas = canvasRef.current;

    if (video.readyState === video.HAVE_ENOUGH_DATA) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      try {
        const imageData = canvas.toDataURL('image/jpeg', 0.7);
        
        const message: VideoFrameMessage = {
          type: 'video_frame',
          image: imageData
        };
        
        wsRef.current.send(JSON.stringify(message));
      } catch (err) {
        console.error('Error sending frame:', err);
      }
    }
  };

  const startSpeech = (): void => {
    if (!('webkitSpeechRecognition' in window)) {
      setError('Speech recognition not supported in this browser. Try Chrome.');
      return;
    }

    if (!isConnected) {
      setError('Please connect first (start video)');
      return;
    }

    if (recognitionRef.current && isAudioActive) {
      // Stop current recognition
      recognitionRef.current.stop();
      setIsAudioActive(false);
      return;
    }

    const recognition = new window.webkitSpeechRecognition();
    recognition.continuous = true;
    recognition.interimResults = false;
    recognition.lang = 'en-US';

    recognition.onstart = () => {
      setIsAudioActive(true);
      setError(null);
      console.log('Speech recognition started');
    };

    recognition.onresult = (event: any) => {
      const last = event.results.length - 1;
      const text = event.results[last][0].transcript;

      console.log('Recognized:', text);

      if (wsRef.current?.readyState === WebSocket.OPEN) {
        const message: SpeechTextMessage = {
          type: 'speech_text',
          text: text
        };
        
        wsRef.current.send(JSON.stringify(message));
      }
    };

    recognition.onerror = (event: any) => {
      console.error('Speech recognition error:', event.error);
      setIsAudioActive(false);
      
      if (event.error !== 'no-speech') {
        setError(`Speech error: ${event.error}`);
      }
    };

    recognition.onend = () => {
      setIsAudioActive(false);
      console.log('Speech recognition ended');
    };

    recognitionRef.current = recognition;
    recognition.start();
  };

  const disconnectAll = (): void => {
    stopVideo();
    
    if (recognitionRef.current) {
      recognitionRef.current.stop();
      recognitionRef.current = null;
    }

    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }

    setIsConnected(false);
    setConnectionStatus('disconnected');
  };

  const getPoseColor = (): string => {
    if (!currentPose || currentPose === 'unknown') return 'text-gray-400';
    if (poseConfidence > 0.7) return 'text-green-400';
    if (poseConfidence > 0.5) return 'text-yellow-400';
    return 'text-orange-400';
  };

  const formatPoseName = (pose: string | null): string => {
    if (!pose || pose === 'unknown') return 'No pose detected';
    return pose.split('_').map(word => 
      word.charAt(0).toUpperCase() + word.slice(1)
    ).join(' ');
  };

  const formatTime = (date: Date): string => {
    return date.toLocaleTimeString('en-US', { 
      hour: '2-digit', 
      minute: '2-digit'
    });
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-purple-900 via-blue-900 to-indigo-900 text-white">
      {/* Header */}
      <div className="border-b border-white/10 bg-black/20 backdrop-blur">
        <div className="max-w-7xl mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Activity className="w-8 h-8 text-purple-400" />
              <div>
                <h1 className="text-2xl font-bold">AI Yoga Coach</h1>
                <p className="text-sm text-gray-400">Real-time posture guidance</p>
              </div>
            </div>
            
            <div className="flex items-center gap-3">
              <div className="flex items-center gap-2">
                {connectionStatus === 'connected' ? (
                  <Wifi className="w-5 h-5 text-green-400" />
                ) : (
                  <WifiOff className="w-5 h-5 text-gray-400" />
                )}
                <span className="text-sm">
                  {connectionStatus === 'connected' ? 'Connected' : 'Disconnected'}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Error Banner */}
      {error && (
        <div className="bg-red-500/20 border-b border-red-500/50 px-4 py-3">
          <div className="max-w-7xl mx-auto flex items-center gap-3">
            <AlertCircle className="w-5 h-5 text-red-400 flex-shrink-0" />
            <p className="text-sm text-red-200">{error}</p>
            <button
              onClick={() => setError(null)}
              className="ml-auto text-red-200 hover:text-white"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>
      )}

      {/* Main Content */}
      <div className="max-w-7xl mx-auto px-4 py-6">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          
          {/* Video Panel */}
          <div className="lg:col-span-2 space-y-4">
            <div className="bg-black/40 backdrop-blur rounded-2xl border border-white/10 overflow-hidden">
              {/* Video Container */}
              <div className="relative aspect-video bg-black/60">
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  className="w-full h-full object-cover"
                />
                <canvas ref={canvasRef} className="hidden" />
                
                {/* Overlay - Pose Info */}
                {isVideoActive && (
                  <div className="absolute top-4 left-4 right-4">
                    <div className="bg-black/60 backdrop-blur rounded-lg px-4 py-3 border border-white/20">
                      <div className="flex items-center justify-between">
                        <div>
                          <p className="text-xs text-gray-400 mb-1">Current Pose</p>
                          <p className={`text-xl font-bold ${getPoseColor()}`}>
                            {formatPoseName(currentPose)}
                          </p>
                        </div>
                        <div className="text-right">
                          <p className="text-xs text-gray-400 mb-1">Confidence</p>
                          <p className="text-xl font-bold">
                            {(poseConfidence * 100).toFixed(0)}%
                          </p>
                        </div>
                      </div>
                      
                      {/* Confidence Bar */}
                      <div className="mt-3 h-2 bg-white/10 rounded-full overflow-hidden">
                        <div
                          className="h-full bg-gradient-to-r from-purple-500 to-blue-500 transition-all duration-300"
                          style={{ width: `${poseConfidence * 100}%` }}
                        />
                      </div>
                    </div>
                  </div>
                )}

                {/* No Video State */}
                {!isVideoActive && (
                  <div className="absolute inset-0 flex items-center justify-center">
                    <div className="text-center">
                      <Video className="w-16 h-16 text-gray-600 mx-auto mb-4" />
                      <p className="text-gray-400">Camera not active</p>
                      <p className="text-sm text-gray-500 mt-2">
                        Click Start Video to begin
                      </p>
                    </div>
                  </div>
                )}
              </div>

              {/* Controls */}
              <div className="p-4 bg-black/20 border-t border-white/10">
                <div className="flex items-center justify-center gap-4">
                  <button
                    onClick={isVideoActive ? stopVideo : startVideo}
                    className={`flex items-center gap-2 px-6 py-3 rounded-xl font-semibold transition-all ${
                      isVideoActive
                        ? 'bg-red-500 hover:bg-red-600'
                        : 'bg-green-500 hover:bg-green-600'
                    }`}
                  >
                    {isVideoActive ? (
                      <>
                        <VideoOff className="w-5 h-5" />
                        Stop Video
                      </>
                    ) : (
                      <>
                        <Camera className="w-5 h-5" />
                        Start Video
                      </>
                    )}
                  </button>

                  <button
                    onClick={startSpeech}
                    disabled={!isConnected}
                    className={`flex items-center gap-2 px-6 py-3 rounded-xl font-semibold transition-all ${
                      isAudioActive
                        ? 'bg-red-500 hover:bg-red-600'
                        : 'bg-blue-500 hover:bg-blue-600 disabled:bg-gray-600 disabled:cursor-not-allowed'
                    }`}
                  >
                    {isAudioActive ? (
                      <>
                        <MicOff className="w-5 h-5" />
                        Stop Speaking
                      </>
                    ) : (
                      <>
                        <Mic className="w-5 h-5" />
                        Speak
                      </>
                    )}
                  </button>
                </div>

                {isAudioActive && (
                  <div className="mt-3 text-center">
                    <div className="inline-flex items-center gap-2 text-sm text-blue-300">
                      <div className="w-2 h-2 bg-red-500 rounded-full animate-pulse" />
                      Listening...
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* Quick Info */}
            <div className="grid grid-cols-3 gap-4">
              <div className="bg-black/40 backdrop-blur rounded-xl border border-white/10 p-4">
                <p className="text-xs text-gray-400 mb-1">Session ID</p>
                <p className="text-sm font-mono truncate">{sessionId.split('-')[0]}</p>
              </div>
              <div className="bg-black/40 backdrop-blur rounded-xl border border-white/10 p-4">
                <p className="text-xs text-gray-400 mb-1">Messages</p>
                <p className="text-xl font-bold">{messages.length}</p>
              </div>
              <div className="bg-black/40 backdrop-blur rounded-xl border border-white/10 p-4">
                <p className="text-xs text-gray-400 mb-1">Status</p>
                <p className="text-sm font-semibold">
                  {isVideoActive ? '🟢 Active' : '⚪ Idle'}
                </p>
              </div>
            </div>
          </div>

          {/* Chat Panel */}
          <div className="lg:col-span-1">
            <div className="bg-black/40 backdrop-blur rounded-2xl border border-white/10 h-[calc(100vh-200px)] flex flex-col">
              {/* Chat Header */}
              <div className="p-4 border-b border-white/10">
                <div className="flex items-center gap-2">
                  <MessageSquare className="w-5 h-5 text-purple-400" />
                  <h2 className="font-semibold">Coaching Chat</h2>
                </div>
              </div>

              {/* Messages */}
              <div className="flex-1 overflow-y-auto p-4 space-y-3">
                {messages.length === 0 ? (
                  <div className="text-center text-gray-500 mt-8">
                    <MessageSquare className="w-12 h-12 mx-auto mb-3 opacity-50" />
                    <p className="text-sm">No messages yet</p>
                    <p className="text-xs mt-2">
                      Start video and speak to get coaching
                    </p>
                  </div>
                ) : (
                  messages.map((msg) => (
                    <div
                      key={msg.id}
                      className={`flex ${
                        msg.role === 'user' ? 'justify-end' : 'justify-start'
                      }`}
                    >
                      <div
                        className={`max-w-[85%] rounded-2xl px-4 py-2 ${
                          msg.role === 'user'
                            ? 'bg-blue-500/80'
                            : msg.role === 'assistant'
                            ? 'bg-purple-500/80'
                            : 'bg-gray-600/80'
                        }`}
                      >
                        <p className="text-sm leading-relaxed">{msg.text}</p>
                        <p className="text-xs text-white/60 mt-1">
                          {formatTime(msg.timestamp)}
                        </p>
                      </div>
                    </div>
                  ))
                )}
                <div ref={messagesEndRef} />
              </div>

              {/* Chat Input Info */}
              <div className="p-4 border-t border-white/10 bg-black/20">
                <p className="text-xs text-gray-400 text-center">
                  Click "Speak" button to send voice messages
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Instructions */}
        <div className="mt-6 bg-black/40 backdrop-blur rounded-2xl border border-white/10 p-6">
          <h3 className="text-lg font-semibold mb-3">How to Use</h3>
          <div className="grid md:grid-cols-3 gap-4 text-sm">
            <div className="flex gap-3">
              <div className="flex-shrink-0 w-8 h-8 bg-purple-500/20 rounded-lg flex items-center justify-center">
                <span className="font-bold text-purple-400">1</span>
              </div>
              <div>
                <p className="font-semibold mb-1">Start Video</p>
                <p className="text-gray-400">Click "Start Video" to activate your camera and connect</p>
              </div>
            </div>
            <div className="flex gap-3">
              <div className="flex-shrink-0 w-8 h-8 bg-purple-500/20 rounded-lg flex items-center justify-center">
                <span className="font-bold text-purple-400">2</span>
              </div>
              <div>
                <p className="font-semibold mb-1">Strike a Pose</p>
                <p className="text-gray-400">Position yourself and hold a yoga pose</p>
              </div>
            </div>
            <div className="flex gap-3">
              <div className="flex-shrink-0 w-8 h-8 bg-purple-500/20 rounded-lg flex items-center justify-center">
                <span className="font-bold text-purple-400">3</span>
              </div>
              <div>
                <p className="font-semibold mb-1">Get Coaching</p>
                <p className="text-gray-400">Click "Speak" to ask questions and get feedback</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default YogaCoachApp;