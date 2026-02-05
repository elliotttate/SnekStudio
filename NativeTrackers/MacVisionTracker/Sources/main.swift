import Foundation
import AVFoundation
import Vision
import CoreMedia
import Darwin
import QuartzCore

let HEADER_SIZE = 256
let FRAME_SIZE = 3072
let RING_SIZE = 256
let STATUS_MAX = 96
let ERROR_MAX = 96
let MAX_BLENDSHAPES = 64
let BLEND_NAME_SIZE = 31

let FRAME_TIMESTAMP_OFFSET = 0
let FRAME_HEAD_ORIGIN_OFFSET = 8
let FRAME_HEAD_QUAT_OFFSET = 20
let FRAME_HEAD_MISSING_OFFSET = 36
let FRAME_HAND_LEFT_ORIGIN_OFFSET = 40
let FRAME_HAND_LEFT_ROT_OFFSET = 52
let FRAME_HAND_LEFT_SCORE_OFFSET = 88
let FRAME_HAND_RIGHT_ORIGIN_OFFSET = 92
let FRAME_HAND_RIGHT_ROT_OFFSET = 104
let FRAME_HAND_RIGHT_SCORE_OFFSET = 140
let FRAME_HAND_LANDMARKS_LEFT_OFFSET = 144
let FRAME_HAND_LANDMARKS_RIGHT_OFFSET = 396
let FRAME_BLEND_COUNT_OFFSET = 648
let FRAME_BLEND_ENTRIES_OFFSET = 652

struct HandData {
    var origin: [Float]
    var rotation: [Float] // 9 values
    var score: Float
    var landmarks: [[Float]] // 21 x 3
    var wristX: Float
}

final class SharedTrackingRingBufferWriter {
    private let fd: Int32
    private let map: UnsafeMutableRawPointer
    private var writeIndex: UInt32 = 0
    private var sequence: UInt32 = 0

    init(path: String) throws {
        let fd = open(path, O_RDWR | O_CREAT, 0o666)
        if fd == -1 {
            throw NSError(domain: "SnekVisionTracker", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to open shared memory file"])
        }
        self.fd = fd
        let totalSize = HEADER_SIZE + (FRAME_SIZE * RING_SIZE)
        if ftruncate(fd, off_t(totalSize)) != 0 {
            close(fd)
            throw NSError(domain: "SnekVisionTracker", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to size shared memory file"])
        }
        let map = mmap(nil, totalSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)
        if map == MAP_FAILED {
            close(fd)
            throw NSError(domain: "SnekVisionTracker", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to mmap shared memory file"])
        }
        self.map = map!
        writeHeader(status: "Initialized", error: "", reset: true)
    }

    deinit {
        let totalSize = HEADER_SIZE + (FRAME_SIZE * RING_SIZE)
        munmap(map, totalSize)
        close(fd)
    }

    private func writeHeader(status: String, error: String, reset: Bool) {
        if reset {
            writeIndex = 0
            sequence = 0
        }

        let statusBytes = Array(status.utf8.prefix(STATUS_MAX))
        let errorBytes = Array(error.utf8.prefix(ERROR_MAX))

        func writeUInt32(_ value: UInt32, _ offset: Int) {
            var v = value.littleEndian
            memcpy(map.advanced(by: offset), &v, MemoryLayout<UInt32>.size)
        }

        // magic "SNTR"
        let magic: [UInt8] = [83, 78, 84, 82]
        magic.withUnsafeBytes { buf in
            memcpy(map, buf.baseAddress, 4)
        }
        writeUInt32(1, 4)
        writeUInt32(UInt32(FRAME_SIZE), 8)
        writeUInt32(UInt32(RING_SIZE), 12)
        writeUInt32(writeIndex, 16)
        writeUInt32(sequence, 20)
        writeUInt32(UInt32(statusBytes.count), 24)
        writeUInt32(UInt32(errorBytes.count), 28)

        // status
        memset(map.advanced(by: 32), 0, STATUS_MAX)
        statusBytes.withUnsafeBytes { buf in
            if let base = buf.baseAddress {
                memcpy(map.advanced(by: 32), base, statusBytes.count)
            }
        }
        // error
        memset(map.advanced(by: 32 + STATUS_MAX), 0, ERROR_MAX)
        errorBytes.withUnsafeBytes { buf in
            if let base = buf.baseAddress {
                memcpy(map.advanced(by: 32 + STATUS_MAX), base, errorBytes.count)
            }
        }
    }

    func setStatus(_ status: String) {
        writeHeader(status: status, error: "", reset: false)
    }

    func setError(_ error: String) {
        writeHeader(status: "", error: error, reset: false)
    }

    func writeFrame(handLeft: HandData?, handRight: HandData?) {
        let nextIndex = (writeIndex + 1) % UInt32(RING_SIZE)
        let frameOffset = HEADER_SIZE + (Int(nextIndex) * FRAME_SIZE)
        let framePtr = map.advanced(by: frameOffset)
        memset(framePtr, 0, FRAME_SIZE)

        func writeUInt64(_ value: UInt64, _ offset: Int) {
            var v = value.littleEndian
            memcpy(framePtr.advanced(by: offset), &v, MemoryLayout<UInt64>.size)
        }
        func writeUInt32(_ value: UInt32, _ offset: Int) {
            var v = value.littleEndian
            memcpy(framePtr.advanced(by: offset), &v, MemoryLayout<UInt32>.size)
        }
        func writeFloat(_ value: Float, _ offset: Int) {
            var v = value.bitPattern.littleEndian
            memcpy(framePtr.advanced(by: offset), &v, MemoryLayout<UInt32>.size)
        }

        let timestampMs = UInt64(Date().timeIntervalSince1970 * 1000.0)
        writeUInt64(timestampMs, FRAME_TIMESTAMP_OFFSET)

        // Head: unavailable in this tracker.
        writeFloat(0.0, FRAME_HEAD_ORIGIN_OFFSET)
        writeFloat(0.0, FRAME_HEAD_ORIGIN_OFFSET + 4)
        writeFloat(0.0, FRAME_HEAD_ORIGIN_OFFSET + 8)
        writeFloat(0.0, FRAME_HEAD_QUAT_OFFSET)
        writeFloat(0.0, FRAME_HEAD_QUAT_OFFSET + 4)
        writeFloat(0.0, FRAME_HEAD_QUAT_OFFSET + 8)
        writeFloat(1.0, FRAME_HEAD_QUAT_OFFSET + 12)
        writeFloat(9999.0, FRAME_HEAD_MISSING_OFFSET)

        func writeHand(_ hand: HandData?, originOffset: Int, rotOffset: Int, scoreOffset: Int, lmsOffset: Int) {
            let origin = hand?.origin ?? [0.0, 0.0, 0.0]
            writeFloat(origin[0], originOffset)
            writeFloat(origin[1], originOffset + 4)
            writeFloat(origin[2], originOffset + 8)

            let rotation = hand?.rotation ?? [1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0]
            for i in 0..<9 {
                writeFloat(rotation[i], rotOffset + (i * 4))
            }

            writeFloat(hand?.score ?? 0.0, scoreOffset)

            let landmarks = hand?.landmarks ?? Array(repeating: [0.0, 0.0, 0.0], count: 21)
            var lOffset = lmsOffset
            for lm in landmarks {
                writeFloat(lm[0], lOffset)
                writeFloat(lm[1], lOffset + 4)
                writeFloat(lm[2], lOffset + 8)
                lOffset += 12
            }
        }

        writeHand(handLeft, originOffset: FRAME_HAND_LEFT_ORIGIN_OFFSET,
                  rotOffset: FRAME_HAND_LEFT_ROT_OFFSET,
                  scoreOffset: FRAME_HAND_LEFT_SCORE_OFFSET,
                  lmsOffset: FRAME_HAND_LANDMARKS_LEFT_OFFSET)

        writeHand(handRight, originOffset: FRAME_HAND_RIGHT_ORIGIN_OFFSET,
                  rotOffset: FRAME_HAND_RIGHT_ROT_OFFSET,
                  scoreOffset: FRAME_HAND_RIGHT_SCORE_OFFSET,
                  lmsOffset: FRAME_HAND_LANDMARKS_RIGHT_OFFSET)

        // Blendshapes empty.
        writeUInt32(0, FRAME_BLEND_COUNT_OFFSET)

        // Update header.
        writeIndex = nextIndex
        sequence = (sequence + 1) & 0xFFFFFFFF
        writeHeader(status: "", error: "", reset: false)
    }
}

final class VisionHandTracker: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let writer: SharedTrackingRingBufferWriter
    private let handRequest = VNDetectHumanHandPoseRequest()
    private var lastFrameTime: CFTimeInterval = 0.0
    private let minInterval: CFTimeInterval

    init(writer: SharedTrackingRingBufferWriter, fps: Double) {
        self.writer = writer
        self.minInterval = 1.0 / max(1.0, fps)
        super.init()
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        let now = CACurrentMediaTime()
        if now - lastFrameTime < minInterval {
            return
        }
        lastFrameTime = now

        let handler = VNImageRequestHandler(cmSampleBuffer: sampleBuffer, orientation: .up, options: [:])
        do {
            try handler.perform([handRequest])
        } catch {
            writer.setError("Vision request failed: \(error)")
            return
        }

        guard let results = handRequest.results, results.count > 0 else {
            writer.writeFrame(handLeft: nil, handRight: nil)
            return
        }

        var hands: [HandData] = []
        for obs in results {
            if let hand = extractHand(obs) {
                hands.append(hand)
            }
        }

        var left: HandData? = nil
        var right: HandData? = nil

        if hands.count == 1 {
            if hands[0].wristX < 0.0 {
                left = hands[0]
            } else {
                right = hands[0]
            }
        } else if hands.count >= 2 {
            hands.sort { $0.wristX < $1.wristX }
            left = hands[0]
            right = hands[1]
        }

        writer.writeFrame(handLeft: left, handRight: right)
    }

    private func extractHand(_ obs: VNHumanHandPoseObservation) -> HandData? {
        let jointNames: [VNHumanHandPoseObservation.JointName] = [
            .wrist,
            .thumbCMC, .thumbMP, .thumbIP, .thumbTip,
            .indexMCP, .indexPIP, .indexDIP, .indexTip,
            .middleMCP, .middlePIP, .middleDIP, .middleTip,
            .ringMCP, .ringPIP, .ringDIP, .ringTip,
            .littleMCP, .littlePIP, .littleDIP, .littleTip
        ]

        var landmarks: [[Float]] = []
        var scoreSum: Float = 0.0
        var scoreCount: Float = 0.0
        var wristX: Float = 0.0

        for (idx, name) in jointNames.enumerated() {
            if let point = try? obs.recognizedPoint(name), point.confidence > 0.0 {
                let x = Float(point.location.x - 0.5)
                let y = Float(0.5 - point.location.y)
                let z: Float = 0.0
                landmarks.append([x, y, z])
                scoreSum += Float(point.confidence)
                scoreCount += 1.0
                if idx == 0 {
                    wristX = x
                }
            } else {
                landmarks.append([0.0, 0.0, 0.0])
            }
        }

        let score = scoreCount > 0 ? (scoreSum / scoreCount) : 0.0
        let origin = landmarks[0]
        let rotation: [Float] = [1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0]

        return HandData(origin: origin, rotation: rotation, score: score, landmarks: landmarks, wristX: wristX)
    }
}

func parseArgs() -> (shmPath: String, fps: Double, deviceIndex: Int) {
    var shmPath = "/tmp/snekstudio_tracking_shm_hands.bin"
    var fps: Double = 60.0
    var fpsExplicitlySet = false
    var minIntervalMs: Double? = nil
    var deviceIndex = -1

    var it = CommandLine.arguments.makeIterator()
    _ = it.next()
    while let arg = it.next() {
        if arg == "--shm-path", let val = it.next() {
            shmPath = val
        } else if arg == "--fps", let val = it.next(), let v = Double(val) {
            fps = v
            fpsExplicitlySet = true
        } else if arg == "--min-interval-ms", let val = it.next(), let v = Double(val) {
            minIntervalMs = v
        } else if arg == "--device", let val = it.next(), let v = Int(val) {
            deviceIndex = v
        }
    }

    if !fpsExplicitlySet, let interval = minIntervalMs, interval > 0.0 {
        fps = 1000.0 / interval
    }

    return (shmPath, fps, deviceIndex)
}

func getCaptureDevice(preferredIndex: Int) -> AVCaptureDevice? {
    let discovery = AVCaptureDevice.DiscoverySession(
        deviceTypes: [.builtInWideAngleCamera, .externalUnknown],
        mediaType: .video,
        position: .unspecified)
    let devices = discovery.devices

    if preferredIndex >= 0 && preferredIndex < devices.count {
        return devices[preferredIndex]
    }

    return AVCaptureDevice.default(for: .video) ?? devices.first
}

func ensureCameraAuthorization() -> Bool {
    switch AVCaptureDevice.authorizationStatus(for: .video) {
    case .authorized:
        return true
    case .notDetermined:
        // Don't block startup waiting on a permission callback from a helper
        // process. Request access and proceed; capture session startup/callbacks
        // will determine whether frames can actually be delivered.
        AVCaptureDevice.requestAccess(for: .video) { _ in }
        return true
    default:
        return false
    }
}

let args = parseArgs()
do {
    let writer = try SharedTrackingRingBufferWriter(path: args.shmPath)
    writer.setStatus("Starting Vision hand tracker")

    if !ensureCameraAuthorization() {
        writer.setError("Camera authorization denied for Vision tracker.")
        exit(1)
    }

    let session = AVCaptureSession()
    session.sessionPreset = .high

    guard let device = getCaptureDevice(preferredIndex: args.deviceIndex) else {
        writer.setError("No video device available.")
        exit(1)
    }
    writer.setStatus("Using camera: \(device.localizedName)")

    let input = try AVCaptureDeviceInput(device: device)
    if session.canAddInput(input) {
        session.addInput(input)
    } else {
        writer.setError("Failed to add video input to capture session.")
        exit(1)
    }

    let output = AVCaptureVideoDataOutput()
    output.videoSettings = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
    ]

    let tracker = VisionHandTracker(writer: writer, fps: args.fps)
    let queue = DispatchQueue(label: "snekstudio.vision.tracker")
    output.setSampleBufferDelegate(tracker, queue: queue)

    if session.canAddOutput(output) {
        session.addOutput(output)
    } else {
        writer.setError("Failed to add video output to capture session.")
        exit(1)
    }

    writer.setStatus("Starting capture session")
    session.startRunning()
    if !session.isRunning {
        writer.setError("Capture session failed to start.")
        exit(1)
    }
    writer.setStatus("Vision capture session running")
    RunLoop.current.run()

} catch {
    fputs("Failed to start Vision tracker: \(error)\n", stderr)
    exit(1)
}
