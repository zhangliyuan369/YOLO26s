function render_ring_scan_preview(runDirectory)
%RENDER_RING_SCAN_PREVIEW Create native square raster tiles with fixed scaling.
% Also writes 8-bit preview copies for viewers that cannot display 16-bit PNGs.
arguments
    runDirectory (1,1) string {mustBeFolder}
end
config = jsondecode(fileread(fullfile(runDirectory,'scan_config.json')));
rows = readtable(fullfile(runDirectory,'measurements.csv'),'TextType','string');
previewDirectory = fullfile(runDirectory,'images_preview');
if ~isfolder(previewDirectory)
    mkdir(previewDirectory);
end
N = config.detectorPixels;
gap = 16;
labelHeight = 48;
top = 60;
nCols = numel(config.radii_um);
nRows = numel(config.distances_mm);
width = max(1100,gap+nCols*(N+gap));
canvasHeight = top+gap+nRows*(N+labelHeight+gap);
mosaic = uint8(255*ones(canvasHeight,width));
for k = 1:height(rows)
    image16 = imread(fullfile(runDirectory,'images_noisy',rows.tag(k)+".png"));
    image8 = uint8(round(double(image16)/257));
    imwrite(image8,fullfile(previewDirectory,rows.tag(k)+".png"));
    rowIndex = floor((k-1)/nCols);
    colIndex = mod(k-1,nCols);
    left = gap+colIndex*(N+gap);
    upper = top+gap+rowIndex*(N+labelHeight+gap)+labelHeight;
    mosaic(upper+(1:N),left+(1:N)) = image8;
end
montagePath = fullfile(runDirectory,'parameter_montage.png');
imwrite(mosaic,montagePath);
% Add text to the raster without resizing axes or resampling any image tile.
imageFile = javaObject('java.io.File',char(montagePath));
canvas = javaMethod('read','javax.imageio.ImageIO',imageFile);
graphics = canvas.createGraphics();
graphicsCleanup = onCleanup(@() graphics.dispose());
graphics.setColor(javaObject('java.awt.Color',0,0,0));
graphics.setFont(javaObject('java.awt.Font','SansSerif',0,18));
graphics.drawString('Single-defect scan: columns = radius a, rows = distance z',gap,25);
graphics.setFont(javaObject('java.awt.Font','SansSerif',0,14));
header = sprintf('Same %.3f mm square crop | 16 um/pixel | fixed intensity scale [0, %.1f] | synthetic noise', ...
    N*config.pixelPitch_m*1e3,config.displayWhite);
graphics.drawString(header,gap,49);
for k = 1:height(rows)
    rowIndex = floor((k-1)/nCols);
    colIndex = mod(k-1,nCols);
    left = gap+colIndex*(N+gap);
    upper = top+gap+rowIndex*(N+labelHeight+gap);
    graphics.drawString(sprintf('a=%g um, z=%g mm', ...
        rows.radius_um(k),rows.distance_mm(k)),left,upper+16);
    flag = '';
    if rows.candidate(k)
        flag = ' | candidate';
    elseif ~rows.convergence_passed(k)
        flag = ' | refine failed';
    end
    label = sprintf('D=%g px, pairs=%d%s', ...
        rows.support_diameter_px(k),rows.resolved_extrema_pairs(k),flag);
    graphics.drawString(label,left,upper+36);
end
written = javaMethod('write','javax.imageio.ImageIO',canvas,'png',imageFile);
assert(written,'Cannot write montage PNG.');
end