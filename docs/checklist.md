# Manual verification

Use the synthetic example for GUI and export checks. Use a separately identified scan and a running Dragonfly session for native operations.

- [ ] Launch the workbench and open the project. Confirm shape, dtype, spacing, and their provenance indicators.
- [ ] Inspect XY, XZ, and YZ. Draw a cube and a cuboid, save, reopen, and compare their half-open bounds.
- [ ] Check 3D sampling and cropping controls. Verify that a display crop does not alter saved volume geometry.
- [ ] Create annotations across two planes and check the sample counts. Erase a stroke and confirm that unrelated annotations remain.
- [ ] Run the histogram and adjust a threshold. Verify interval inclusion with a boundary intensity, including the uint16 upper edge if applicable.
- [ ] Select a connected component, assign a hydraulic domain, and clear a subset. Delete an overlapping ROI in a disposable project and inspect the surviving assignments.
- [ ] Export a single ROI, a union, or separate packages. Verify the ZIP hash, member hashes, dimensions, and geometry on read-back.
- [ ] For Dragonfly, verify the bridge handshake and actual Channel GUID. Check capability states before invoking a native action.
- [ ] Read back a native ROI or a MultiROI label and compare voxel counts and bounds. If it is used as a spatial class, check the final labels and overlap counts.
- [ ] Record which interactive tools were only opened and which produced results. Verify source identity again before comparing runs.

The [validation page](validation.md) gives the observed 60R results. A successful software or package check does not establish mineral identity or calibrated hydraulic properties.
