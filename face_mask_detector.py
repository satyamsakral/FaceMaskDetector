import os, cv2, time, numpy as np
from threading import Thread
from flask import Flask, Response, render_template_string
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, Input
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

train_path = 'dataset/train'
val_path = 'dataset/val'
saved_model = 'mask_detector.h5'
img_size = (224, 224)
batch = 32
epoch_count = 30
seed_val = 42
face_xml = 'haarcascade_frontalface_default.xml'

train_gen = ImageDataGenerator(
    rescale=1/255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest'
)
val_gen = ImageDataGenerator(rescale=1/255)

train_flow = train_gen.flow_from_directory(
    train_path, target_size=img_size, batch_size=batch, class_mode='binary', seed=seed_val
)
val_flow = val_gen.flow_from_directory(
    val_path, target_size=img_size, batch_size=batch, class_mode='binary', seed=seed_val
)

def make_model(drop=0.3, lr=1e-4):
    base = MobileNetV2(weights='imagenet', include_top=False, input_tensor=Input(shape=img_size+(3,)))
    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(drop)(x)
    out = Dense(1, activation='sigmoid')(x)
    model = Model(base.input, out)
    for layer in base.layers: layer.trainable = False
    model.compile(optimizer=Adam(lr), loss='binary_crossentropy', metrics=['accuracy'])
    return model

def tune_model(hp_list, save_file=saved_model):
    best_acc = 0
    best_temp = None
    for hp in hp_list:
        m = make_model(drop=hp['drop'], lr=hp['lr'])
        cb = [
            EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3),
            ModelCheckpoint('temp_model.h5', monitor='val_accuracy', save_best_only=True)
        ]
        hist = m.fit(train_flow, validation_data=val_flow, epochs=epoch_count, callbacks=cb, verbose=1)
        acc = max(hist.history['val_accuracy'])
        if acc > best_acc:
            best_acc = acc
            best_temp = 'temp_model.h5'
    if best_temp:
        os.replace(best_temp, save_file)
    return best_acc

def train_model():
    hp = [
        {'drop':0.3,'lr':1e-4},
        {'drop':0.4,'lr':1e-4},
        {'drop':0.3,'lr':5e-5}
    ]
    tune_model(hp, saved_model)
    m = load_model(saved_model)
    for layer in m.layers: layer.trainable = True
    m.compile(optimizer=Adam(1e-5), loss='binary_crossentropy', metrics=['accuracy'])
    cb = [
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3),
        ModelCheckpoint(saved_model, save_best_only=True)
    ]
    m.fit(train_flow, validation_data=val_flow, epochs=8, callbacks=cb)
    m.save(saved_model)

def prep_face(img):
    p = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    p = cv2.resize(p, img_size)
    p = p.astype('float32') / 255.0
    return np.expand_dims(p, axis=0)

app = Flask(__name__)

class LiveCamera:
    def __init__(self, cam_id=0):
        self.cam = cv2.VideoCapture(cam_id)
        self.keep_go = True
        self.face_model = cv2.CascadeClassifier(face_xml)
        self.curr_frame = None
        self.model = None
        try: self.model = load_model(saved_model)
        except: self.model = None
        Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while self.keep_go:
            ok, frame = self.cam.read()
            if not ok: continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_model.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
            for (x,y,w,h) in faces:
                x1, y1 = max(0, x-10), max(0, y-10)
                x2, y2 = x+w+10, y+h+10
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0 and self.model:
                    fr = prep_face(crop)
                    p = float(self.model.predict(fr)[0][0])
                    label = "Mask" if p < 0.5 else "No Mask"
                    col = (0,255,0) if label == "Mask" else (0,0,255)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), col, 2)
                    cv2.putText(frame, f"{label} {p:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
            _, buff = cv2.imencode('.jpg', frame)
            self.curr_frame = buff.tobytes()
            time.sleep(0.01)

    def get(self):
        return self.curr_frame

    def stop(self):
        self.keep_go = False
        self.cam.release()

@app.route('/')
def home():
    return render_template_string("""
        <html><body style='text-align:center'>
        <h2>Mask Detection Live</h2>
        <img src='/stream' width='720'>
        </body></html>
    """)

def frame_stream(cam):
    while True:
        f = cam.get()
        if f:
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + f + b'\r\n'

@app.route('/stream')
def stream():
    return Response(frame_stream(app.config['cam']), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--cam', type=int, default=0)
    args = ap.parse_args()

    if args.train:
        train_model()

    if args.run:
        app.config['cam'] = LiveCamera(cam_id=args.cam)
        try: app.run(host='0.0.0.0', port=5000, debug=False)
        finally: app.config['cam'].stop()
