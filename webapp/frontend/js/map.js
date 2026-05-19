/**
 * OpenLayers map manager for trajectory visualization
 */

class TrajectoryMap {
    constructor() {
        this.map = null;
        this.contextLayer = null;
        this.predictedLayer = null;
        this.groundTruthLayer = null;
        this.drawnPoints = [];
        this.drawInteraction = null;
        this.drawSource = null;
        this.drawLayer = null;
        this.init();
    }
    
    init() {
        // Create map
        this.map = new ol.Map({
            target: 'map',
            layers: [
                new ol.layer.Tile({
                    source: new ol.source.OSM()
                })
            ],
            view: new ol.View({
                center: ol.proj.fromLonLat([0, 50]),
                zoom: 5
            })
        });
        
        // Create vector layers
        this.contextLayer = this.createVectorLayer('#64b5f6', 4);
        this.predictedLayer = this.createVectorLayer('#ef5350', 4);
        this.groundTruthLayer = this.createVectorLayer('#66bb6a', 4);
        
        this.map.addLayer(this.contextLayer);
        this.map.addLayer(this.predictedLayer);
        this.map.addLayer(this.groundTruthLayer);
        
        // Create draw layer
        this.drawSource = new ol.source.Vector();
        this.drawLayer = new ol.layer.Vector({
            source: this.drawSource,
            style: new ol.style.Style({
                image: new ol.style.Circle({
                    radius: 6,
                    fill: new ol.style.Fill({ color: '#4fc3f7' }),
                    stroke: new ol.style.Stroke({ color: '#fff', width: 2 })
                }),
                stroke: new ol.style.Stroke({
                    color: '#4fc3f7',
                    width: 3
                })
            })
        });
        this.map.addLayer(this.drawLayer);
    }
    
    createVectorLayer(color, width) {
        const source = new ol.source.Vector();
        const layer = new ol.layer.Vector({
            source: source,
            style: (feature) => {
                const kind = feature.get('kind');
                if (kind === 'h3-cell') {
                    return new ol.style.Style({
                        fill: new ol.style.Fill({
                            color: this.hexToRgba(color, 0.18)
                        }),
                        stroke: new ol.style.Stroke({
                            color: this.hexToRgba(color, 0.9),
                            width: 2
                        }),
                        zIndex: 1
                    });
                }
                if (kind === 'h3-path-cell') {
                    return new ol.style.Style({
                        fill: new ol.style.Fill({
                            color: this.hexToRgba(color, 0.08)
                        }),
                        stroke: new ol.style.Stroke({
                            color: this.hexToRgba(color, 0.45),
                            width: 1
                        }),
                        zIndex: 0
                    });
                }
                if (kind === 'trajectory-line') {
                    return new ol.style.Style({
                        stroke: new ol.style.Stroke({
                            color: color,
                            width: width
                        }),
                        zIndex: 3
                    });
                }
                return new ol.style.Style({
                    image: new ol.style.Circle({
                        radius: 5,
                        fill: new ol.style.Fill({ color: color }),
                        stroke: new ol.style.Stroke({ color: '#fff', width: 1 })
                    }),
                    zIndex: 4
                });
            }
        });
        return layer;
    }

    hexToRgba(hex, alpha) {
        const value = hex.replace('#', '');
        const r = parseInt(value.slice(0, 2), 16);
        const g = parseInt(value.slice(2, 4), 16);
        const b = parseInt(value.slice(4, 6), 16);
        return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }
    
    coordsToLineString(coords) {
        const transformed = coords.map(([lat, lon]) => 
            ol.proj.fromLonLat([lon, lat])
        );
        return new ol.geom.LineString(transformed);
    }
    
    coordsToMultiPoint(coords) {
        const transformed = coords.map(([lat, lon]) => 
            ol.proj.fromLonLat([lon, lat])
        );
        return new ol.geom.MultiPoint(transformed);
    }

    boundaryToPolygon(boundary) {
        const ring = boundary.map(([lat, lon]) => ol.proj.fromLonLat([lon, lat]));
        return new ol.geom.Polygon([ring]);
    }

    addH3Cells(layer, boundaries, kind = 'h3-cell') {
        if (!boundaries || boundaries.length === 0) return;
        boundaries.forEach(boundary => {
            if (!boundary || boundary.length < 4) return;
            const feature = new ol.Feature({
                geometry: this.boundaryToPolygon(boundary)
            });
            feature.set('kind', kind);
            layer.getSource().addFeature(feature);
        });
    }

    addTrajectory(layer, coords, h3Boundaries, pathH3Boundaries = null) {
        this.addH3Cells(layer, pathH3Boundaries, 'h3-path-cell');
        this.addH3Cells(layer, h3Boundaries, 'h3-cell');

        if (!coords || coords.length === 0) return;

        const line = new ol.Feature({
            geometry: this.coordsToLineString(coords)
        });
        line.set('kind', 'trajectory-line');
        layer.getSource().addFeature(line);

        const points = new ol.Feature({
            geometry: this.coordsToMultiPoint(coords)
        });
        points.set('kind', 'trajectory-points');
        layer.getSource().addFeature(points);
    }
    
    displaySample(sample) {
        // Clear existing
        this.contextLayer.getSource().clear();
        this.predictedLayer.getSource().clear();
        this.groundTruthLayer.getSource().clear();
        
        this.addTrajectory(this.contextLayer, sample.context_coords, sample.context_h3_boundaries, sample.context_path_h3_boundaries);
        this.addTrajectory(this.predictedLayer, sample.predicted_coords, sample.predicted_h3_boundaries, sample.predicted_path_h3_boundaries);
        this.addTrajectory(this.groundTruthLayer, sample.ground_truth_coords, sample.ground_truth_h3_boundaries, sample.ground_truth_path_h3_boundaries);
        
        // Fit view
        this.fitToFeatures();
    }
    
    displayNewPrediction(
        contextCoords,
        predictedCoords,
        contextH3Boundaries = null,
        predictedH3Boundaries = null,
        contextPathH3Boundaries = null,
        predictedPathH3Boundaries = null
    ) {
        // Clear predicted layer
        this.predictedLayer.getSource().clear();
        
        // Update context
        this.contextLayer.getSource().clear();
        this.addTrajectory(this.contextLayer, contextCoords, contextH3Boundaries, contextPathH3Boundaries);
        this.addTrajectory(this.predictedLayer, predictedCoords, predictedH3Boundaries, predictedPathH3Boundaries);
        
        this.fitToFeatures();
    }
    
    fitToFeatures() {
        const allFeatures = [
            ...this.contextLayer.getSource().getFeatures(),
            ...this.predictedLayer.getSource().getFeatures(),
            ...this.groundTruthLayer.getSource().getFeatures(),
            ...this.drawSource.getFeatures()
        ];
        
        if (allFeatures.length > 0) {
            const extent = new ol.extent.boundingExtent([]);
            allFeatures.forEach(f => {
                ol.extent.extend(extent, f.getGeometry().getExtent());
            });
            
            const padding = 100;
            this.map.getView().fit(extent, {
                padding: [padding, padding, padding, padding],
                maxZoom: 12
            });
        }
    }
    
    enableDrawMode(enabled) {
        if (enabled) {
            this.drawInteraction = new ol.interaction.Draw({
                source: this.drawSource,
                type: 'LineString'
            });
            
            this.drawInteraction.on('drawend', (event) => {
                const geometry = event.feature.getGeometry();
                this.drawnPoints = geometry.getCoordinates().map(coord => {
                    const [lon, lat] = ol.proj.toLonLat(coord);
                    return [lat, lon];
                });
            });
            
            this.map.addInteraction(this.drawInteraction);
        } else {
            if (this.drawInteraction) {
                this.map.removeInteraction(this.drawInteraction);
                this.drawInteraction = null;
            }
        }
    }
    
    clearDrawing() {
        this.drawSource.clear();
        this.drawnPoints = [];
    }
    
    getDrawnPoints() {
        return this.drawnPoints;
    }
    
    clearAll() {
        this.contextLayer.getSource().clear();
        this.predictedLayer.getSource().clear();
        this.groundTruthLayer.getSource().clear();
        this.drawSource.clear();
        this.drawnPoints = [];
    }
}
