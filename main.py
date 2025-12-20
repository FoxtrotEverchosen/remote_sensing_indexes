import sys
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QFileDialog,
    QComboBox, QVBoxLayout, QHBoxLayout, QFrame
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap, QPainter, QLinearGradient, QColor, QFont


class ColorBarWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(60)

    def paintEvent(self, event):
        painter = QPainter(self)

        gradient = QLinearGradient(0, 0, 0, self.height())

        gradient.setColorAt(0.0, QColor(0, 100, 0))
        gradient.setColorAt(0.3, QColor(144, 238, 144))
        gradient.setColorAt(0.5, QColor(255, 255, 0))
        gradient.setColorAt(0.7, QColor(255, 144, 0))
        gradient.setColorAt(1.0, QColor(255, 0, 0))

        painter.fillRect(10, 10, 20, self.height() - 20, gradient)

        painter.setFont(QFont("Arial", 9))
        painter.drawText(35, 15, "1.0")
        painter.drawText(35, self.height() // 2, "0.0")
        painter.drawText(35, self.height() - 10, "-1.0")


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PyQt5 Analysis App")
        self.resize(1000, 700)

        self.file_label = QLabel("Directory with required files: <none>")
        self.file_label.setWordWrap(True)

        self.choose_file_btn = QPushButton("Choose directory")
        self.choose_file_btn.clicked.connect(self.choose_directory)

        row1_layout = QHBoxLayout()
        row1_layout.addWidget(self.file_label, stretch=1)
        row1_layout.addWidget(self.choose_file_btn)

        method_label = QLabel("Method:")

        self.method_combo = QComboBox()
        self.method_combo.addItems([
            "NDVI",
            "EVI",
            "SAVI",
            "NDRE",
            "NDMI",
            "NDWI",
            "NDBI"
        ])

        row2_layout = QHBoxLayout()
        row2_layout.addWidget(method_label)
        row2_layout.addWidget(self.method_combo, stretch=1)

        self.calculate_btn = QPushButton("Calculate")
        self.calculate_btn.clicked.connect(self.calculate_and_show)

        self.map_area = QFrame()
        self.map_area.setFrameShape(QFrame.StyledPanel)
        self.map_area.setMinimumHeight(250)

        map_placeholder = QLabel("Calculated map will appear here")
        map_placeholder.setAlignment(Qt.AlignCenter)

        self.map_layout = QHBoxLayout(self.map_area)

        self.image_label = QLabel("Calculated map will appear here")
        self.image_label.setAlignment(Qt.AlignCenter)

        self.colorbar = ColorBarWidget()

        self.map_layout.addWidget(self.image_label, stretch=1)
        self.map_layout.addWidget(self.colorbar)

        main_layout = QVBoxLayout()
        main_layout.addLayout(row1_layout)
        main_layout.addLayout(row2_layout)
        main_layout.addWidget(self.calculate_btn)
        main_layout.addWidget(self.map_area, stretch=1)

        self.setLayout(main_layout)
        self.selected_path = None

    def choose_directory(self):
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "Choose folder to analyze",
            ""
        )

        if folder_path:
            self.file_label.setText(f"Directory with required files: {folder_path}")
            self.selected_path = folder_path

    def calculate_and_show(self):
        selected_index = self.method_combo.currentText()
        if self.selected_path is None:
            return

        match selected_index:
            case "NDVI":
                image = calculate_ndvi(self.selected_path)
            case "EVI":
                image = calculate_evi(self.selected_path)
            case "SAVI":
                image = calculate_savi(self.selected_path)
            case "NDRE":
                image = calculate_ndre(self.selected_path)
            case "NDMI":
                image = calculate_ndmi(self.selected_path)
            case "NDWI":
                image = calculate_ndwi(self.selected_path)
            case "NDBI":
                image = calculate_ndbi(self.selected_path)
            case _:
                image = None

        if image:
            pix_image = cv2.imread(image)
            if pix_image is not None:
                self.show_image(pix_image)

        print(f"Calculating using {selected_index}")

    def show_image(self, image):
        pixmap = cv2_to_qpixmap(image)

        self.image_label.setPixmap(
            pixmap.scaled(
                self.image_label.width(),
                self.image_label.height(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )


def calculate_ndvi(path):
    nir_path = None
    red_path = None

    for file in os.listdir(path):
        if "B04" in file:
            red_path = os.path.join(path, file)
        elif "B08" in file:
            nir_path = os.path.join(path, file)

    if red_path is None or nir_path is None:
        return

    red = cv2.imread(red_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    nir = cv2.imread(nir_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)

    red /= 255.0
    nir /= 255.0

    ndvi = (nir - red) / (nir + red + 1e-6)
    ndvi_colored = create_colored_index(ndvi)

    output_file = os.path.join(path, "NDVI.jpg")
    cv2.imwrite(output_file, ndvi_colored)
    return output_file


def calculate_evi(path):
    nir_path = None
    red_path = None
    blue_path = None

    for file in os.listdir(path):
        if "B04" in file:
            red_path = os.path.join(path, file)
        elif "B08" in file:
            nir_path = os.path.join(path, file)
        elif "B02" in file:
            blue_path = os.path.join(path, file)

    if red_path is None or nir_path is None or blue_path is None:
        return

    red = cv2.imread(red_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    nir = cv2.imread(nir_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    blue = cv2.imread(blue_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)

    red /= 255.0
    nir /= 255.0
    blue /= 255.0

    evi = 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1e-6)
    evi_colored = create_colored_index(evi)

    output_file = os.path.join(path, "EVI.jpg")
    cv2.imwrite(output_file, evi_colored)
    return output_file


def calculate_savi(path):
    L = 0.5
    nir_path = None
    red_path = None

    for file in os.listdir(path):
        if "B04" in file:
            red_path = os.path.join(path, file)
        elif "B08" in file:
            nir_path = os.path.join(path, file)

    if red_path is None or nir_path is None:
        return

    red = cv2.imread(red_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    nir = cv2.imread(nir_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)

    red /= 255.0
    nir /= 255.0

    savi = (1 + L) * (nir - red) / (nir + red + L + 1e-6)
    savi_colored = create_colored_index(savi)

    output_file = os.path.join(path, "SAVI.jpg")
    cv2.imwrite(output_file, savi_colored)
    return output_file


def calculate_ndre(path):
    nir_path = None
    red_edge_path = None

    for file in os.listdir(path):
        if "B05" in file:
            red_edge_path = os.path.join(path, file)
        elif "B08" in file:
            nir_path = os.path.join(path, file)

    if red_edge_path is None or nir_path is None:
        return

    red_edge = cv2.imread(red_edge_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    nir = cv2.imread(nir_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)

    red_edge /= 255.0
    nir /= 255.0

    ndre = (nir - red_edge) / (nir + red_edge + 1e-6)
    ndre_colored = create_colored_index(ndre)

    output_file = os.path.join(path, "NDRE.jpg")
    cv2.imwrite(output_file, ndre_colored)
    return output_file


def calculate_ndmi(path):
    nir_path = None
    swir_path = None

    for file in os.listdir(path):
        if "B11" in file:
            swir_path = os.path.join(path, file)
        elif "B08" in file:
            nir_path = os.path.join(path, file)

    if swir_path is None or nir_path is None:
        return

    swir = cv2.imread(swir_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    nir = cv2.imread(nir_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)

    swir /= 255.0
    nir /= 255.0

    ndmi = (nir - swir) / (nir + swir + 1e-6)
    ndmi_colored = create_colored_index(ndmi)

    output_file = os.path.join(path, "NDMI.jpg")
    cv2.imwrite(output_file, ndmi_colored)
    return output_file


def calculate_ndwi(path):
    nir_path = None
    green_path = None

    for file in os.listdir(path):
        if "B03" in file:
            green_path = os.path.join(path, file)
        elif "B08" in file:
            nir_path = os.path.join(path, file)

    if green_path is None or nir_path is None:
        return

    green = cv2.imread(green_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    nir = cv2.imread(nir_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)

    green /= 255.0
    nir /= 255.0

    ndwi = (green - nir) / (green + nir + 1e-6)
    ndwi_colored = create_colored_index(ndwi)

    output_file = os.path.join(path, "NDWI.jpg")
    cv2.imwrite(output_file, ndwi_colored)
    return output_file


def calculate_ndbi(path):
    nir_path = None
    swir_path = None

    for file in os.listdir(path):
        if "B11" in file:
            swir_path = os.path.join(path, file)
        elif "B08" in file:
            nir_path = os.path.join(path, file)

    if swir_path is None or nir_path is None:
        return

    swir = cv2.imread(swir_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    nir = cv2.imread(nir_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)

    swir /= 255.0
    nir /= 255.0

    ndbi = (swir - nir) / (swir + nir + 1e-6)
    ndbi_colored = create_colored_index(ndbi)

    output_file = os.path.join(path, "NDMI.jpg")
    cv2.imwrite(output_file, ndbi_colored)
    return output_file


def create_colored_index(base_index):

    red_mask = base_index < 0.0
    brown_mask = (base_index >= 0.0) & (base_index < 0.2)
    yellow_mask = (base_index >= 0.2) & (base_index < 0.5)
    lgreen_mask = (base_index >= 0.5) & (base_index < 0.7)
    dgreen_mask = (base_index >= 0.7)

    base_index_scaled = ((base_index + 1) / 2 * 255).astype(np.uint8)
    colored_index = cv2.cvtColor(base_index_scaled, cv2.COLOR_GRAY2BGR)

    colored_index[red_mask] = [0, 0, 255]
    colored_index[brown_mask] = [0, 144, 255]
    colored_index[yellow_mask] = [0, 255, 255]
    colored_index[lgreen_mask] = [144, 238, 144]
    colored_index[dgreen_mask] = [0, 100, 0]

    return colored_index


def cv2_to_qpixmap(image):
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb_image.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)

    return QPixmap.fromImage(qimg)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
