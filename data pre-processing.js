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
  joinCol = joinCol.map(function(obj) { 
    var img1 = ee.Image(obj.get("primary")); 
    var img2 = ee.Image(obj.get("secondary")); 
    return img1.addBands(img2);
  }); 
  return ee.ImageCollection(joinCol); 
}

// 指数计算
function addS2Indices(img) {
  img = ee.Image(img);
  var nir = img.select('B8');
  var red = img.select('B4');
  var green = img.select('B3');
  var blue = img.select('B2');
  var swir1 = img.select('B11');

  var ndvi = img.normalizedDifference(['B8', 'B4']).rename('NDVI').toFloat();
  var gndvi = img.normalizedDifference(['B8', 'B3']).rename('GNDVI').toFloat();
  var ndmi = img.normalizedDifference(['B8', 'B11']).rename('NDMI').toFloat();
  
  var msavi = img.expression('(2 * NIR + 1 - sqrt(pow((2 * NIR + 1), 2) - 8 * (NIR - RED))) / 2', {
    'NIR': nir, 'RED': red}).rename('MSAVI').toFloat();
  
  var evi = img.expression('2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))', {
    'NIR': nir, 'RED': red, 'BLUE': blue}).rename('EVI').toFloat();
    
  var arvi = img.expression('(NIR - (RED - (BLUE - RED))) / (NIR + (RED - (BLUE - RED)))', {
    'NIR': nir, 'RED': red, 'BLUE': blue}).rename('ARVI').toFloat();
    
  var vari = img.expression('(GREEN - RED) / (GREEN + RED - BLUE)', {
    'GREEN': green, 'RED': red, 'BLUE': blue}).rename('VARI').toFloat();
    
  var sipi = img.expression('(NIR - BLUE) / (NIR - RED)', {
    'NIR': nir, 'BLUE': blue, 'RED': red}).rename('SIPI').toFloat();

  return img.addBands([ndvi, msavi, gndvi, ndmi, arvi, evi, vari, sipi]);
}

// 加载 S2 与 S1
var imgCol = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
              .filterDate(startDate.advance(-1, 'month'), endDate.advance(1, 'month'))
              .filterBounds(roi)
              .map(function(img){return img.clip(roi)})
              .map(scaleImage); 
              
var imgCloudCol = ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY")
                    .filterDate(startDate.advance(-1, 'month'), endDate.advance(1, 'month'))
                    .filterBounds(roi)
                    .map(function(img){return img.clip(roi)});
                
var S2col = getMergeImages(imgCol, imgCloudCol)
              .map(function(img){return rmCloudByProbability(img, 95)})
              .map(addS2Indices);

var S1col = ee.ImageCollection("COPERNICUS/S1_GRD")
              .filterBounds(roi)
              .filterDate(startDate, endDate)
              .filter(ee.Filter.eq('instrumentMode', 'IW'))
              .select(['VV', 'VH']);

// =======================================================
// 3. 物候特征计算
// =======================================================
// 3.1 计算年度最大、最小 NDVI 及 振幅
var annMax = S2col.select('NDVI').max().rename('AnnMax').toFloat();
var annMin = S2col.select('NDVI').min().rename('AnnMin').toFloat();
var annAmp = annMax.subtract(annMin).rename('AnnAmp').toFloat();

// 3.2 计算峰值时间 (AnnMaxArg - NDVI 最大的那一天)
// 为每张影像添加 DOY (Day of Year) 波段
var s2WithDoy = S2col.map(function(img) {
  var doy = ee.Date(img.get('system:time_start')).getRelative('day', 'year');
  var doyBand = ee.Image.constant(doy).rename('doy').toFloat();
  return img.addBands(doyBand);
});
// 使用 qualityMosaic 提取 NDVI 最大时的 doy 值
var annMaxArg = s2WithDoy.qualityMosaic('NDVI').select('doy').rename('AnnMaxArg').toFloat();

var phenoFeat = ee.Image.cat([annMax, annMin, annAmp, annMaxArg]);

// =======================================================
// 4. 季节性特征构建 (1-3, 4-6, 6-9, 9-12)
// =======================================================
function getSeasonalFeatures(s2, s1, startMonth, endMonth, seasonName) {
  var s2Sub = s2.filter(ee.Filter.calendarRange(startMonth, endMonth, 'month')).median();
  var s1Sub = s1.filter(ee.Filter.calendarRange(startMonth, endMonth, 'month')).median();
  
  var spectral = s2Sub.select(['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12','NDVI','MSAVI','GNDVI','NDMI','ARVI','EVI','VARI','SIPI']);
  var polar = s1Sub.select(['VV', 'VH']);
  
  var combined = spectral.addBands(polar);
  var newNames = combined.bandNames().map(function(n){
    return ee.String(seasonName).cat('_').cat(n);
  });
  return combined.rename(newNames);
}

var T1Feat = getSeasonalFeatures(S2col, S1col, 1, 3, 'T1');
var T2Feat = getSeasonalFeatures(S2col, S1col, 4, 6, 'T2');
var T3Feat = getSeasonalFeatures(S2col, S1col, 6, 9, 'T3');
var T4Feat = getSeasonalFeatures(S2col, S1col, 9, 12, 'T4');

// 纹理与地形
var s2Median = S2col.filterDate(startDate, endDate).median();
var texture = s2Median.select('B8').multiply(1000).toInt().glcmTexture({size: 3})
                .select(['B8_contrast', 'B8_corr', 'B8_ent']).rename(['Text_Contrast', 'Text_Corr', 'Text_Ent']);

var dem = ee.Image("USGS/SRTMGL1_003").clip(roi);
var terrain = ee.Terrain.products(dem).select(['elevation','slope','aspect']).rename(['Topo_Elev', 'Topo_Slope', 'Topo_Aspect']);


var finalFeatures = ee.Image.cat([T1Feat, T2Feat, T3Feat, T4Feat, phenoFeat, texture, terrain]).float();
print('最终特征总数:', finalFeatures.bandNames().length());

// --- 图层显示 ---
// 1. 季节 NDVI 检查
var ndviVis = {min: 0, max: 0.8, palette: ['white', 'green']};
Map.addLayer(T1Feat.select('T1_NDVI'), ndviVis, 'T1 (1-3月) NDVI', false);
Map.addLayer(T2Feat.select('T2_NDVI'), ndviVis, 'T2 (4-6月) NDVI', false);
Map.addLayer(T3Feat.select('T3_NDVI'), ndviVis, 'T3 (6-9月) NDVI', false);
Map.addLayer(T4Feat.select('T4_NDVI'), ndviVis, 'T4 (9-12月) NDVI', false);

// 2. 物候特征检查
Map.addLayer(annMax, ndviVis, '物候: AnnMax (年最大值)');
Map.addLayer(annMin, {min: 0, max: 0.4, palette: ['white', 'blue']}, '物候: AnnMin (年最小值)', false);
Map.addLayer(annAmp, {min: 0, max: 0.6, palette: ['white', 'red']}, '物候: AnnAmp (年振幅)', false);
Map.addLayer(annMaxArg, {min: 100, max: 300, palette: ['yellow', 'green', 'brown']}, '物候: AnnMaxArg (峰值天数)');

// 采样导出 CSV
var glc = ee.ImageCollection("projects/sat-io/open-datasets/GLC-FCS30D/annual").mosaic().select('b'+(year-2000+1));
var fromList = [71,72, 61,62, 51,52, 91,92,120,121,122,152,10,11,12,20,130,140,150,153,181,182,183,184,185,186,81,82,187,190,200,201,202,210,220];
var toList =   [1,1,   2,2,   3,3,   4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5];
var label = glc.remap(fromList, toList, 5).rename('class').clip(roi);

var samples = finalFeatures.addBands(label).stratifiedSample({
  numPoints: 1000,
  classBand: 'class',
  region: roi,
  scale: 10,
  geometries: true,
  seed: 42,
  tileScale: 16
});

Export.table.toDrive({
  collection: samples,
  description: 'XiAn_Forest_Features_PhenoNoInterp_2020',
  fileFormat: 'CSV'
});