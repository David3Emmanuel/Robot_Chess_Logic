import cv2

def main():
    camera = cv2.VideoCapture(0)
    stitcher = cv2.Stitcher.create()

    frames = []
    
    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                break
            
            cv2.imshow("Camera Feed", frame)

            # waitKey returns an int; mask with 0xFF to get the key value
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord(' '):
                frames.append(frame)
    except KeyboardInterrupt: pass
    finally:
        camera.release()
        cv2.destroyAllWindows()
    
    ret, stitched_frame = stitcher.stitch(frames)
    if ret == cv2.Stitcher_OK:
        cv2.imwrite("stitched_output.jpg", stitched_frame)

if __name__ == "__main__":
    main()
