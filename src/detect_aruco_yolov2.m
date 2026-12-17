%% ArUco Marker Localisation — YOLOv2 Object Detector (ResNet-18 Backbone)
% Trains and evaluates a YOLOv2 object detector using a pretrained ResNet-18
% feature extraction backbone ('res5b_relu') on ground-truth bounding-box
% annotations (BBData.mat) for scene-level ArUco marker localisation.
%
% Dataset split: 70% training / 10% validation / 20% testing

clear; clc; close all;
rng(0);

%% Configuration
dataFileName = fullfile(pwd, 'data', 'BBData.mat');  % Contains labelsGroundTruth table
inputSize    = [224 224 3];
numClasses   = 1;
numAnchors   = 1;
featureLayer = 'res5b_relu';

%% Load Ground-Truth Table & Partition (70% / 10% / 20%)
load(dataFileName, 'labelsGroundTruth');

nTotal         = height(labelsGroundTruth);
idxTrainEnd    = floor(0.70 * nTotal);
idxValEnd      = idxTrainEnd + floor(0.10 * nTotal);

trainingDataTable   = labelsGroundTruth(1:idxTrainEnd, :);
validationDataTable = labelsGroundTruth(idxTrainEnd + 1 : idxValEnd, :);
testDataTable       = labelsGroundTruth(idxValEnd + 1 : end, :);

% Build combined image + bounding-box datastores
trainingData   = combine(imageDatastore(trainingDataTable.fileNames), ...
                         boxLabelDatastore(trainingDataTable(:, 2:end)));
validationData = combine(imageDatastore(validationDataTable.fileNames), ...
                         boxLabelDatastore(validationDataTable(:, 2:end)));
testData       = combine(imageDatastore(testDataTable.fileNames), ...
                         boxLabelDatastore(testDataTable(:, 2:end)));

%% Estimate Anchor Boxes & Construct YOLOv2 Network
anchorBoxes = estimateAnchorBoxes(trainingData, numAnchors);
lgraph      = yolov2Layers(inputSize, numClasses, anchorBoxes, resnet18, featureLayer);

%% Training Options (Adam, GPU)
options = trainingOptions('adam', ...
    'InitialLearnRate', 0.001, ...
    'MiniBatchSize', 12, ...
    'MaxEpochs', 100, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', validationData, ...
    'ValidationFrequency', 10, ...
    'Verbose', true, ...
    'VerboseFrequency', 20, ...
    'CheckpointPath', tempdir, ...
    'Plots', 'training-progress', ...
    'ExecutionEnvironment', 'gpu');

%% Train YOLOv2 Detector
detector = trainYOLOv2ObjectDetector(trainingData, lgraph, options);

%% Evaluate Detection Precision on Held-Out Test Set
detectionResults = detect(detector, testData, 'MiniBatchSize', 12);
[ap, recall, precision] = evaluateDetectionPrecision(detectionResults, testData);
fprintf('Test Average Precision (AP): %.3f\n', ap);

figure('Name', 'YOLOv2 Precision-Recall Curve', 'Color', 'w');
plot(recall, precision, 'LineWidth', 2);
grid on;
xlabel('Recall'); ylabel('Precision');
title(sprintf('YOLOv2 (ResNet-18) Detection Precision (AP = %.2f)', ap));

%% Visualise Sample Detection Output
imExample = imread(testDataTable.fileNames{1});
[bboxes, scores, labels] = detect(detector, imExample);
if ~isempty(bboxes)
    annotations = cellstr(string(labels) + ": " + compose('%.2f', scores));
    imOut = insertObjectAnnotation(imExample, 'rectangle', bboxes, annotations, ...
        'LineWidth', 3, 'FontSize', 16);
else
    imOut = imExample;
end

figure('Name', 'Sample ArUco Detection', 'Color', 'w');
imshow(imOut);
title('YOLOv2 (ResNet-18) ArUco Marker Localisation');

save('trained_yolov2_aruco.mat', 'detector', 'testDataTable', 'ap');
