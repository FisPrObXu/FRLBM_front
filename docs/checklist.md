# Manual verification

Use an [included example](../examples/README.md) for GUI and export checks. Use a separately identified scan and a running Dragonfly session for native operations.

- [ ] Launch the workbench and open the project. Confirm shape, dtype, spacing, and their provenance indicators.

  ![Review a scan or demo before analysis](assets/steps/source-identity.svg)
- [ ] Inspect XY, XZ, and YZ. Draw a cube and a cuboid, save, reopen, and compare their half-open bounds.

  ![Draw and save a volumetric region](assets/steps/roi.svg)
- [ ] Check 3D sampling and cropping controls. Verify that a display crop does not alter saved volume geometry.

  ![Set the 3D preview](assets/steps/crop.svg)
- [ ] Create annotations across two planes and check the sample counts. Erase a stroke and confirm that unrelated annotations remain.

  ![Add foreground and background examples](assets/steps/brush.svg)
- [ ] Run the histogram and adjust a threshold. Verify interval inclusion with a boundary intensity, including the uint16 upper edge if applicable.

  ![Apply and review phase boundaries](assets/steps/thresholds.svg)
- [ ] Select a connected component, assign a hydraulic domain, and clear a subset. Delete an overlapping ROI in a disposable project and inspect the surviving assignments.

  ![Clear assignments and check survivors](assets/steps/clear-domains.svg)
- [ ] Export a single ROI, a union, or separate packages. Review the exported files, dimensions, and geometry after extraction.

  ![Produce a verified structure package](assets/steps/export.svg)
- [ ] For Dragonfly, verify the bridge handshake and actual Channel GUID. Check capability states before invoking a native action.

  ![Confirm the selected Channel or ROI](assets/steps/df-connect.svg)
- [ ] Read back a native ROI or a MultiROI label and compare voxel counts and bounds. If it is used as a spatial class, check the final labels and overlap counts.

  ![Make a spatial class from the result](assets/steps/df-readback.svg)
- [ ] Record which interactive tools were only opened and which produced results. Verify source identity again before comparing runs.

  ![Record what the operator verified](assets/steps/operator-evidence.svg)

The [example walkthrough](validation.md) shows the supplied structure export. A successful software or package check does not establish mineral identity or calibrated hydraulic properties.
