 1. 研究区与基础设置
// =======================================================
var table = ee.FeatureCollection("projects/ee-yhaiyhai780780/assets/Cina_all");
var roi = table.filter(ee.Filter.eq("市", "西安市"));
Map.centerObject(roi, 10);

var year = 2020;
var startDate = ee.Date(year + '-01-01');
var endDate = ee.Date(year + '-12-31');

// =======================================================
// 2. 预处理函数与指数计算
// =======================================================
function rmCloudByProbability(image, thread) { 
  var prob = image.select("probability"); 
  return image.updateMask(prob.lte(thread)); 
} 

function scaleImage(image) { 
  var time_start = image.get("system:time_start"); 
  return image.divide(10000).set("system:time_start", time_start); 
}

function getMergeImages(primary, secondary) { 
  var join = ee.Join.inner();         
  var filter = ee.Filter.equals({leftField: 'system:index', rightField: 'system:index'}); 
  var joinCol = join.apply(primary, secondary, filter);
  return ee.ImageCollection(joinCol.map(function(obj) { 
    var img1 = ee.Image(obj.get("primary")); 
    var img2 = ee.Image(obj.get("secondary")); 
    return img1.addBands(img2);
  })); 
}

function addS2Indices(img) {
  img = ee.Image(img);
  var nir = img.select('B8');
  var red = img.select('B4');
  var green = img.select('B3');
  var blue = img.select('B2');
  
  var ndvi = img.normalizedDifference(['B8', 'B4']).rename('NDVI').toFloat();
  var gndvi = img.normalizedDifference(['B8', 'B3']).rename('GNDVI').toFloat();
  var ndmi = img.normalizedDifference(['B8', 'B11']).rename('NDMI').toFloat();
  var msavi = img.expression('(2*NIR+1-sqrt(pow((2*NIR+1),2)-8*(NIR-RED)))/2', {'NIR':nir,'RED':red}).rename('MSAVI').toFloat();
  var evi = img.expression('2.5*((NIR-RED)/(NIR+6*RED-7.5*BLUE+1))', {'NIR':nir,'RED':red,'BLUE':blue}).rename('EVI').toFloat();
  var arvi = img.expression('(NIR-(RED-(BLUE-RED)))/(NIR+(RED-(BLUE-RED)))', {'NIR':nir,'RED':red,'BLUE':blue}).rename('ARVI').toFloat();
  var vari = img.expression('(GREEN-RED)/(GREEN+RED-BLUE)', {'GREEN':green,'RED':red,'BLUE':blue}).rename('VARI').toFloat();
  var sipi = img.expression('(NIR-BLUE)/(NIR-RED)', {'NIR':nir,'BLUE':blue,'RED':red}).rename('SIPI').toFloat();

  return img.addBands([ndvi, msavi, gndvi, ndmi, arvi, evi, vari, sipi]);
}

var imgCol = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
              .filterDate(startDate.advance(-1, 'month'), endDate.advance(1, 'month'))
              .filterBounds(roi).map(function(img){return img.clip(roi)}).map(scaleImage); 
var imgCloudCol = ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY")
                    .filterDate(startDate.advance(-1, 'month'), endDate.advance(1, 'month'))
                    .filterBounds(roi).map(function(img){return img.clip(roi)});
var S2col = getMergeImages(imgCol, imgCloudCol).map(function(img){return rmCloudByProbability(img, 95)}).map(addS2Indices);
var S1col = ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(roi).filterDate(startDate, endDate)
              .filter(ee.Filter.eq('instrumentMode', 'IW')).select(['VV', 'VH']);

// =======================================================
// 3. 特征构建
// =======================================================
var annMax = S2col.select('NDVI').max().rename('AnnMax');
var annMin = S2col.select('NDVI').min().rename('AnnMin');
var annAmp = annMax.subtract(annMin).rename('AnnAmp');
var s2WithDoy = S2col.map(function(img) {
  var doy = ee.Date(img.get('system:time_start')).getRelative('day', 'year');
  return img.addBands(ee.Image.constant(doy).rename('AnnMaxArg').toFloat());
});
var annMaxArg = s2WithDoy.qualityMosaic('NDVI').select('AnnMaxArg');

function getSeasonalFeatures(s2, s1, startMonth, endMonth, seasonName) {
  var s2Sub = s2.filter(ee.Filter.calendarRange(startMonth, endMonth, 'month')).median();
  var s1Sub = s1.filter(ee.Filter.calendarRange(startMonth, endMonth, 'month')).median();
  var combined = s2Sub.select(['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12','NDVI','MSAVI','GNDVI','NDMI','ARVI','EVI','VARI','SIPI'])
                  .addBands(s1Sub.select(['VV', 'VH']));
  return combined.rename(combined.bandNames().map(function(n){ return ee.String(seasonName).cat('_').cat(n); }));
}

var T1Feat = getSeasonalFeatures(S2col, S1col, 1, 3, 'T1');
var T2Feat = getSeasonalFeatures(S2col, S1col, 4, 6, 'T2');
var T3Feat = getSeasonalFeatures(S2col, S1col, 6, 9, 'T3');
var T4Feat = getSeasonalFeatures(S2col, S1col, 9, 12, 'T4');

var texture = S2col.filterDate(startDate, endDate).median().select('B8').multiply(1000).toInt().glcmTexture({size: 3})
                .select(['B8_contrast', 'B8_corr', 'B8_ent']).rename(['Text_Contrast', 'Text_Corr', 'Text_Ent']);
var dem = ee.Image("USGS/SRTMGL1_003").clip(roi);
var terrain = ee.Terrain.products(dem).select(['elevation','slope','aspect']).rename(['Topo_Elev', 'Topo_Slope', 'Topo_Aspect']);

var finalFeatures = ee.Image.cat([T1Feat, T2Feat, T3Feat, T4Feat, annMax, annMin, annAmp, annMaxArg, texture, terrain]).float();

// =======================================================
// 4. 样本切分、模型训练与精度验证
// =======================================================
var labelName = 'class'; 
var sampleCSV = ee.FeatureCollection("projects/ee-yhaiyhai780780/assets/XiAn_Forest_Features_2020_500");

// 1. 为样本添加随机数，用于切分
var sampleWithRandom = sampleCSV.randomColumn('random');

// 2. 划分训练集 (80%) 和 验证集 (20%)
var trainingSet = sampleWithRandom.filter(ee.Filter.lt('random', 0.8));
var validationSet = sampleWithRandom.filter(ee.Filter.gte('random', 0.8));

// 3. 获取特征列名
var featureNames = sampleCSV.first().propertyNames()
                      .removeAll([labelName, 'system:index', 'geometry', 'id', 'cclass', 'random']);

// 4. 训练梯度提升树 (GBT)
var classifier = ee.Classifier.smileGradientTreeBoost({
  numberOfTrees: 100,
  shrinkage: 0.1,
  maxNodes: 32
}).train({
  features: trainingSet,
  classProperty: labelName,
  inputProperties: featureNames
});

// 5. 对验证集进行预测
var validated = validationSet.classify(classifier);

// 6. 计算混淆矩阵 (Error Matrix)
var errorMatrix = validated.errorMatrix(labelName, 'classification');

// 7. 打印各项精度指标
print('--- 精度验证结果 ---');
print('混淆矩阵:', errorMatrix);
print('总体精度 (Overall Accuracy):', errorMatrix.accuracy());
print('Kappa 系数:', errorMatrix.kappa());
print('生产者精度 (Producer Accuracy):', errorMatrix.producersAccuracy());
print('用户精度 (User Accuracy/Consumer Accuracy):', errorMatrix.consumersAccuracy());

// =======================================================
// 5. 全区分类与导出
// =======================================================
var classifiedResult = finalFeatures.select(featureNames).classify(classifier);

// 可视化
Map.addLayer(classifiedResult, {min: 1, max: 5, palette: ['green', 'yellow', 'red', 'blue', 'purple']}, 'GBT Classification');

// 导出到 Google Drive
Export.image.toDrive({
  image: classifiedResult,
  description: 'XiAn_GBT_2020',
  folder: 'GEE_Output',
  fileNamePrefix: 'XiAn_Forest_GBT_Final',
  region: roi.geometry(),
  scale: 10,
  maxPixels: 1e13,
  crs: 'EPSG:4326',
  fileFormat: 'GeoTIFF'
});

print('--- 任务执行完毕 ---');