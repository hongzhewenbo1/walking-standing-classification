import SwiftUI
import CoreMotion
import TensorFlowLite

/// Main view controller for the magnetometer-based activity recognition app
struct ContentView: View {
    // MARK: - State Properties
    
    /// Indicates whether the magnetometer is currently running
    @State private var isRunning = false
    /// Background color that changes based on the model's prediction
    @State private var backgroundColor = Color.white
    /// Log of model predictions
    @State private var logText = ""
    /// Log of magnetometer readings
    @State private var magnetometerLogText = ""
    
    // MARK: - Private Properties
    
    /// Core Motion manager for accessing device motion data
    private let motionManager = CMMotionManager()
    /// Queue for processing motion updates
    private let queue = OperationQueue()
    
    /// Circular buffer to store magnetometer readings
    @State private var buffer = [Float](repeating: 0, count: 100)
    /// Current index in the circular buffer
    @State private var bufferIndex = 0
    /// Counter for magnetometer updates
    @State private var magnetometerUpdateCount = 0
    
    /// TensorFlow Lite interpreter for running the neural network model
    private var interpreter: Interpreter?
    
    // MARK: - Initialization
    
    init() {
        do {
            // Load the TensorFlow Lite model from the app bundle
            guard let modelPath = Bundle.main.path(forResource: "best_CNN", ofType: "tflite") else {
                fatalError("Failed to locate the TensorFlow Lite model file")
            }
            interpreter = try Interpreter(modelPath: modelPath)
            try interpreter?.allocateTensors()
        } catch {
            print("Failed to initialize TensorFlow Lite interpreter: \(error.localizedDescription)")
        }
    }
    
    // MARK: - View Body
    
    var body: some View {
        ZStack {
            // Dynamic gradient background based on the current prediction
            LinearGradient(gradient: Gradient(colors: [backgroundColor.opacity(0.95), backgroundColor.opacity(0.95)]), startPoint: .topLeading, endPoint: .bottomTrailing)
                .edgesIgnoringSafeArea(.all)

            VStack {
                HStack(spacing: 20) {
                    LogView(title: "Prediction", content: logText)
                    LogView(title: "Magneto Log", content: magnetometerLogText)
                }
                .frame(height: 400)
                
                // Start/Stop button for magnetometer updates
                Button(action: {
                    self.isRunning.toggle()
                    if self.isRunning {
                        self.startMagnetometerUpdates()
                    } else {
                        self.stopMagnetometerUpdates()
                        self.backgroundColor = .white
                        self.logText = ""
                        self.magnetometerLogText = ""
                    }
                }) {
                    Text(isRunning ? "Stop" : "Start")
                        .font(.system(size: 24, weight: .bold, design: .rounded))
                        .padding(.horizontal, 40)
                        .padding(.vertical, 20)
                        .background(Color.blue)
                        .foregroundColor(.white)
                        .cornerRadius(30)
                        .shadow(color: .black.opacity(0.3), radius: 5, x: 0, y: 3)
                }
                .padding(.top, 50)
            }
            .padding()
        }
    }
    
    // MARK: - Magnetometer Methods
    
    /// Starts updating magnetometer data
    func startMagnetometerUpdates() {
        guard motionManager.isDeviceMotionAvailable else {
            print("Device motion is not available on this device")
            return
        }
        
        motionManager.deviceMotionUpdateInterval = 1.0 / 100.0 // 100 Hz update rate
        
        motionManager.startDeviceMotionUpdates(using: .xMagneticNorthZVertical, to: queue) { (motion, error) in
            guard let motion = motion else {
                if let error = error {
                    print("Device motion error: \(error.localizedDescription)")
                }
                return
            }
            
            let calibratedMagneticField = motion.magneticField.field
            
            // Calculate the magnitude of the magnetic field vector
            let absoluteMagnetometerValue = sqrt(
                pow(calibratedMagneticField.x, 2) +
                pow(calibratedMagneticField.y, 2) +
                pow(calibratedMagneticField.z, 2)
            )
            
            // Update the circular buffer with the new magnetometer reading
            self.buffer[self.bufferIndex] = Float(absoluteMagnetometerValue)
            self.bufferIndex = (self.bufferIndex + 1) % 100
            
            self.magnetometerUpdateCount += 1
            
            // Update the magnetometer log on the main thread
            DispatchQueue.main.async {
                self.magnetometerLogText = "X: \(calibratedMagneticField.x)\nY: \(calibratedMagneticField.y)\nZ: \(calibratedMagneticField.z)\nAbsolute: \(absoluteMagnetometerValue)\n"
            }
            
            // Run inference every 100 data points
            if self.magnetometerUpdateCount % 100 == 0 {
                self.runInference()
            }
        }
    }
    
    /// Stops updating magnetometer data
    func stopMagnetometerUpdates() {
        motionManager.stopDeviceMotionUpdates()
        magnetometerUpdateCount = 0
    }
    
    // MARK: - Inference Method
    
    /// Runs inference on the collected magnetometer data using the TensorFlow Lite model
    func runInference() {
        guard let interpreter = interpreter else {
            print("TensorFlow Lite interpreter not initialized")
            return
        }
        
        do {
            let inputTensor = try interpreter.input(at: 0)
            
            // Ensure the interpreter's tensors are allocated
            try interpreter.allocateTensors()
            
            // Copy the magnetometer buffer data to the input tensor
            try interpreter.copy(Data(buffer: UnsafeBufferPointer(start: &buffer, count: buffer.count)), toInputAt: 0)
            
            // Run inference
            try interpreter.invoke()
            
            // Retrieve the output tensor data
            let outputTensor = try interpreter.output(at: 0)
            let results = outputTensor.data.toArray(type: Float32.self)
            
            print("Number of output classes: \(results.count)")
            
            DispatchQueue.main.async {
                // Format and log the inference results
                let formattedResults = "[\(results.map { String(format: "%.2f", $0) }.joined(separator: ", "))]"
                self.logText += "\(formattedResults)\n"
                
                // Update the background color based on the highest probability class
                if let maxIndex = results.firstIndex(of: results.max()!) {
                    switch maxIndex {
                    case 0:
                        self.backgroundColor = .red    // Class 0: red
                    case 1:
                        self.backgroundColor = .green  // Class 1: green
                    case 2:
                        self.backgroundColor = .orange // Class 2: orange
                    default:
                        break
                    }
                }
            }
            
            // Alternative binary classification logic (commented out)
            /*
            if let result = results.first {
                DispatchQueue.main.async {
                    self.backgroundColor = result > 0.5 ? .green : .red
                }
            }
            */
        } catch {
            print("Failed to run inference: \(error.localizedDescription)")
        }
    }
}

// MARK: - Data Extension

extension Data {
    /// Converts Data to an array of a specified numeric type
    func toArray<T>(type: T.Type) -> [T] where T: AdditiveArithmetic {
        var array = [T](repeating: T.zero, count: self.count / MemoryLayout<T>.stride)
        _ = array.withUnsafeMutableBytes { self.copyBytes(to: $0) }
        return array
    }
}

// MARK: - LogView

/// A custom view for displaying scrollable log content
struct LogView: View {
    let title: String
    let content: String

    @State private var scrollProxy: ScrollViewProxy?

    var body: some View {
        VStack {
            Text(title)
                .font(.system(size: 18, weight: .semibold, design: .rounded))
                .padding(.top)

            ScrollViewReader { proxy in
                ScrollView {
                    Text(content)
                        .font(.system(size: 14, design: .monospaced))
                        .padding()
                        .background(Color.white.opacity(0.8))
                        .cornerRadius(10)
                        .id("bottom")
                }
                .onChange(of: content) { _ in
                    withAnimation {
                        proxy.scrollTo("bottom", anchor: .bottom)
                    }
                }
                .onAppear {
                    scrollProxy = proxy
                }
            }
        }
        .padding()
        .background(Color.black.opacity(0.1))
        .cornerRadius(15)
        .shadow(color: .black.opacity(0.2), radius: 5, x: 0, y: 3)
    }
}
