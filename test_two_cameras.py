"""
OAK-D 카메라 2대 동시 테스트 (depthai 3.x)
- 두 카메라의 RGB 영상을 동시에 표시
- ESC 또는 'q' 키로 종료
"""

import depthai as dai
import cv2
import time


def build_pipeline(device):
    pipeline = dai.Pipeline(defaultDevice=device)
    cam = pipeline.create(dai.node.Camera)
    cam.build()
    out = cam.requestOutput((640, 480), dai.ImgFrame.Type.BGR888p)
    q = out.createOutputQueue()
    return pipeline, q


def main():
    print("=== OAK-D 카메라 2대 동시 테스트 ===\n")

    device_infos = dai.Device.getAllAvailableDevices()
    print(f"감지된 카메라 수: {len(device_infos)}")

    if len(device_infos) < 2:
        print("오류: 2대의 카메라가 필요합니다!")
        for i, info in enumerate(device_infos):
            print(f"  {i}: deviceId={info.deviceId}, State={info.state.name}")
        return

    for i, info in enumerate(device_infos):
        print(f"  카메라 {i}: deviceId={info.deviceId}")

    print("\n카메라 1 연결 중...")
    dev1 = dai.Device(device_infos[0])
    pipeline1, q1 = build_pipeline(dev1)
    pipeline1.start()
    print("  카메라 1 연결 완료")

    print("카메라 2 연결 중...")
    dev2 = dai.Device(device_infos[1])
    pipeline2, q2 = build_pipeline(dev2)
    pipeline2.start()
    print("  카메라 2 연결 완료")

    print("\n두 카메라 영상 표시 중... (ESC 또는 'q'로 종료)\n")

    fps_time = time.time()
    frame_count = 0

    try:
        while pipeline1.isRunning() and pipeline2.isRunning():
            f1 = q1.tryGet()
            if f1 is not None:
                frame1 = f1.getCvFrame()
                cv2.putText(frame1, "Camera 1", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow("Camera 1", frame1)

            f2 = q2.tryGet()
            if f2 is not None:
                frame2 = f2.getCvFrame()
                cv2.putText(frame2, "Camera 2", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow("Camera 2", frame2)

            frame_count += 1
            if frame_count % 60 == 0:
                elapsed = time.time() - fps_time
                print(f"  FPS: {frame_count / elapsed:.1f}")
                frame_count = 0
                fps_time = time.time()

            key = cv2.waitKey(1)
            if key == 27 or key == ord('q'):
                break

    finally:
        print("\n카메라 종료 중...")
        pipeline1.stop()
        pipeline2.stop()
        cv2.destroyAllWindows()
        print("완료!")


if __name__ == "__main__":
    main()
