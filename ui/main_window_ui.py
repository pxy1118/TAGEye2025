# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'main_window.ui'
##
## Created by: Qt User Interface Compiler version 6.8.2
##
## WARNING! All changes made in this file will be lost when recompiling UI file!
################################################################################

from PySide6.QtCore import (QCoreApplication, QDate, QDateTime, QLocale,
    QMetaObject, QObject, QPoint, QRect,
    QSize, QTime, QUrl, Qt)
from PySide6.QtGui import (QBrush, QColor, QConicalGradient, QCursor,
    QFont, QFontDatabase, QGradient, QIcon,
    QImage, QKeySequence, QLinearGradient, QPainter,
    QPalette, QPixmap, QRadialGradient, QTransform)
from PySide6.QtWidgets import (QApplication, QCheckBox, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QListView, QMainWindow,
    QMenuBar, QPushButton, QSizePolicy, QStatusBar,
    QVBoxLayout, QWidget)

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        if not MainWindow.objectName():
            MainWindow.setObjectName(u"MainWindow")
        MainWindow.resize(1200, 800)
        self.centralwidget = QWidget(MainWindow)
        self.centralwidget.setObjectName(u"centralwidget")
        self.horizontalLayout_3 = QHBoxLayout(self.centralwidget)
        self.horizontalLayout_3.setObjectName(u"horizontalLayout_3")
        self.verticalLayout = QVBoxLayout()
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.frameViews = QFrame(self.centralwidget)
        self.frameViews.setObjectName(u"frameViews")
        self.frameViews.setFrameShape(QFrame.Box)
        self.frameViews.setFrameShadow(QFrame.Sunken)
        self.horizontalLayout = QHBoxLayout(self.frameViews)
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.labelRawImage = QLabel(self.frameViews)
        self.labelRawImage.setObjectName(u"labelRawImage")
        sizePolicy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.labelRawImage.sizePolicy().hasHeightForWidth())
        self.labelRawImage.setSizePolicy(sizePolicy)
        self.labelRawImage.setMinimumSize(QSize(320, 240))
        self.labelRawImage.setAlignment(Qt.AlignCenter)

        self.horizontalLayout.addWidget(self.labelRawImage)

        self.line = QFrame(self.frameViews)
        self.line.setObjectName(u"line")
        self.line.setFrameShape(QFrame.Shape.VLine)
        self.line.setFrameShadow(QFrame.Shadow.Sunken)

        self.horizontalLayout.addWidget(self.line)

        self.labelDepthImage = QLabel(self.frameViews)
        self.labelDepthImage.setObjectName(u"labelDepthImage")
        sizePolicy.setHeightForWidth(self.labelDepthImage.sizePolicy().hasHeightForWidth())
        self.labelDepthImage.setSizePolicy(sizePolicy)
        self.labelDepthImage.setMinimumSize(QSize(320, 240))
        self.labelDepthImage.setAlignment(Qt.AlignCenter)

        self.horizontalLayout.addWidget(self.labelDepthImage)


        self.verticalLayout.addWidget(self.frameViews)

        self.line_2 = QFrame(self.centralwidget)
        self.line_2.setObjectName(u"line_2")
        self.line_2.setFrameShape(QFrame.Shape.HLine)
        self.line_2.setFrameShadow(QFrame.Shadow.Sunken)

        self.verticalLayout.addWidget(self.line_2)

        self.labelResultImage = QLabel(self.centralwidget)
        self.labelResultImage.setObjectName(u"labelResultImage")
        sizePolicy.setHeightForWidth(self.labelResultImage.sizePolicy().hasHeightForWidth())
        self.labelResultImage.setSizePolicy(sizePolicy)
        self.labelResultImage.setMinimumSize(QSize(640, 480))
        self.labelResultImage.setAlignment(Qt.AlignCenter)

        self.verticalLayout.addWidget(self.labelResultImage)


        self.horizontalLayout_3.addLayout(self.verticalLayout)

        self.line_3 = QFrame(self.centralwidget)
        self.line_3.setObjectName(u"line_3")
        self.line_3.setFrameShape(QFrame.Shape.VLine)
        self.line_3.setFrameShadow(QFrame.Shadow.Sunken)

        self.horizontalLayout_3.addWidget(self.line_3)

        self.verticalLayout_2 = QVBoxLayout()
        self.verticalLayout_2.setObjectName(u"verticalLayout_2")
        self.frameControls = QFrame(self.centralwidget)
        self.frameControls.setObjectName(u"frameControls")
        sizePolicy1 = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        sizePolicy1.setHorizontalStretch(0)
        sizePolicy1.setVerticalStretch(0)
        sizePolicy1.setHeightForWidth(self.frameControls.sizePolicy().hasHeightForWidth())
        self.frameControls.setSizePolicy(sizePolicy1)
        self.frameControls.setMinimumSize(QSize(280, 0))
        self.frameControls.setMaximumSize(QSize(280, 16777215))
        self.frameControls.setFrameShape(QFrame.Panel)
        self.frameControls.setFrameShadow(QFrame.Raised)
        self.verticalLayout_3 = QVBoxLayout(self.frameControls)
        self.verticalLayout_3.setObjectName(u"verticalLayout_3")
        self.labelControlTitle = QLabel(self.frameControls)
        self.labelControlTitle.setObjectName(u"labelControlTitle")
        font = QFont()
        font.setPointSize(12)
        font.setBold(True)
        self.labelControlTitle.setFont(font)
        self.labelControlTitle.setAlignment(Qt.AlignCenter)

        self.verticalLayout_3.addWidget(self.labelControlTitle)

        self.line_4 = QFrame(self.frameControls)
        self.line_4.setObjectName(u"line_4")
        self.line_4.setFrameShape(QFrame.Shape.HLine)
        self.line_4.setFrameShadow(QFrame.Shadow.Sunken)

        self.verticalLayout_3.addWidget(self.line_4)

        self.horizontalLayout_2 = QHBoxLayout()
        self.horizontalLayout_2.setObjectName(u"horizontalLayout_2")
        self.buttonOpenCam = QPushButton(self.frameControls)
        self.buttonOpenCam.setObjectName(u"buttonOpenCam")

        self.horizontalLayout_2.addWidget(self.buttonOpenCam)

        self.buttonCloseCam = QPushButton(self.frameControls)
        self.buttonCloseCam.setObjectName(u"buttonCloseCam")
        self.buttonCloseCam.setEnabled(False)

        self.horizontalLayout_2.addWidget(self.buttonCloseCam)


        self.verticalLayout_3.addLayout(self.horizontalLayout_2)

        self.checkboxDepthAdd = QCheckBox(self.frameControls)
        self.checkboxDepthAdd.setObjectName(u"checkboxDepthAdd")
        self.checkboxDepthAdd.setChecked(True)

        self.verticalLayout_3.addWidget(self.checkboxDepthAdd)

        self.line_5 = QFrame(self.frameControls)
        self.line_5.setObjectName(u"line_5")
        self.line_5.setFrameShape(QFrame.Shape.HLine)
        self.line_5.setFrameShadow(QFrame.Shadow.Sunken)

        self.verticalLayout_3.addWidget(self.line_5)

        self.gridLayout = QGridLayout()
        self.gridLayout.setObjectName(u"gridLayout")
        self.buttonStartSquareDetection = QPushButton(self.frameControls)
        self.buttonStartSquareDetection.setObjectName(u"buttonStartSquareDetection")
        self.buttonStartSquareDetection.setEnabled(False)

        self.gridLayout.addWidget(self.buttonStartSquareDetection, 0, 0, 1, 1)

        self.buttonStartRoundDetection = QPushButton(self.frameControls)
        self.buttonStartRoundDetection.setObjectName(u"buttonStartRoundDetection")
        self.buttonStartRoundDetection.setEnabled(False)

        self.gridLayout.addWidget(self.buttonStartRoundDetection, 0, 1, 1, 1)

        self.buttonStopDetection = QPushButton(self.frameControls)
        self.buttonStopDetection.setObjectName(u"buttonStopDetection")
        self.buttonStopDetection.setEnabled(False)

        self.gridLayout.addWidget(self.buttonStopDetection, 1, 0, 1, 2)


        self.verticalLayout_3.addLayout(self.gridLayout)

        self.line_6 = QFrame(self.frameControls)
        self.line_6.setObjectName(u"line_6")
        self.line_6.setFrameShape(QFrame.Shape.HLine)
        self.line_6.setFrameShadow(QFrame.Shadow.Sunken)

        self.verticalLayout_3.addWidget(self.line_6)

        self.labelFPS = QLabel(self.frameControls)
        self.labelFPS.setObjectName(u"labelFPS")
        font1 = QFont()
        font1.setPointSize(10)
        self.labelFPS.setFont(font1)

        self.verticalLayout_3.addWidget(self.labelFPS)

        self.labelStatus = QLabel(self.frameControls)
        self.labelStatus.setObjectName(u"labelStatus")
        font2 = QFont()
        font2.setPointSize(10)
        font2.setBold(True)
        self.labelStatus.setFont(font2)

        self.verticalLayout_3.addWidget(self.labelStatus)

        self.line_7 = QFrame(self.frameControls)
        self.line_7.setObjectName(u"line_7")
        self.line_7.setFrameShape(QFrame.Shape.HLine)
        self.line_7.setFrameShadow(QFrame.Shadow.Sunken)

        self.verticalLayout_3.addWidget(self.line_7)

        self.buttonTurnTable = QPushButton(self.frameControls)
        self.buttonTurnTable.setObjectName(u"buttonTurnTable")
        self.buttonTurnTable.setEnabled(False)

        self.verticalLayout_3.addWidget(self.buttonTurnTable)

        self.labelResult = QLabel(self.frameControls)
        self.labelResult.setObjectName(u"labelResult")
        self.labelResult.setFont(font1)

        self.verticalLayout_3.addWidget(self.labelResult)

        self.listViewResults = QListView(self.frameControls)
        self.listViewResults.setObjectName(u"listViewResults")
        sizePolicy.setHeightForWidth(self.listViewResults.sizePolicy().hasHeightForWidth())
        self.listViewResults.setSizePolicy(sizePolicy)
        self.listViewResults.setMaximumSize(QSize(16777215, 16777215))

        self.verticalLayout_3.addWidget(self.listViewResults)


        self.verticalLayout_2.addWidget(self.frameControls)


        self.horizontalLayout_3.addLayout(self.verticalLayout_2)

        MainWindow.setCentralWidget(self.centralwidget)
        self.menubar = QMenuBar(MainWindow)
        self.menubar.setObjectName(u"menubar")
        self.menubar.setGeometry(QRect(0, 0, 1200, 21))
        MainWindow.setMenuBar(self.menubar)
        self.statusbar = QStatusBar(MainWindow)
        self.statusbar.setObjectName(u"statusbar")
        MainWindow.setStatusBar(self.statusbar)

        self.retranslateUi(MainWindow)

        QMetaObject.connectSlotsByName(MainWindow)
    # setupUi

    def retranslateUi(self, MainWindow):
        MainWindow.setWindowTitle(QCoreApplication.translate("MainWindow", u"TAGEye2025", None))
        self.labelRawImage.setText(QCoreApplication.translate("MainWindow", u"\u539f\u59cb\u56fe\u50cf", None))
        self.labelDepthImage.setText(QCoreApplication.translate("MainWindow", u"\u6df1\u5ea6\u56fe\u50cf", None))
        self.labelResultImage.setText(QCoreApplication.translate("MainWindow", u"\u68c0\u6d4b\u7ed3\u679c", None))
        self.labelControlTitle.setText(QCoreApplication.translate("MainWindow", u"\u63a7\u5236\u9762\u677f", None))
        self.buttonOpenCam.setText(QCoreApplication.translate("MainWindow", u"\u6253\u5f00\u76f8\u673a", None))
        self.buttonCloseCam.setText(QCoreApplication.translate("MainWindow", u"\u5173\u95ed\u76f8\u673a", None))
        self.checkboxDepthAdd.setText(QCoreApplication.translate("MainWindow", u"\u6df1\u5ea6\u53e0\u52a0\u5f69\u8272\u56fe\u50cf", None))
        self.buttonStartSquareDetection.setText(QCoreApplication.translate("MainWindow", u"\u65b9\u684c\u68c0\u6d4b", None))
        self.buttonStartRoundDetection.setText(QCoreApplication.translate("MainWindow", u"\u5706\u684c\u68c0\u6d4b", None))
        self.buttonStopDetection.setText(QCoreApplication.translate("MainWindow", u"\u505c\u6b62\u68c0\u6d4b", None))
        self.labelFPS.setText(QCoreApplication.translate("MainWindow", u"FPS: 0.0", None))
        self.labelStatus.setText(QCoreApplication.translate("MainWindow", u"\u72b6\u6001: \u5df2\u5c31\u7eea", None))
        self.buttonTurnTable.setText(QCoreApplication.translate("MainWindow", u"\u8f6c\u52a8\u8f6c\u53f0", None))
        self.labelResult.setText(QCoreApplication.translate("MainWindow", u"\u68c0\u6d4b\u7ed3\u679c:", None))
    # retranslateUi

