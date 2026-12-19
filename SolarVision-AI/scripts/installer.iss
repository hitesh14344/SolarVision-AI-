; Inno Setup Script for SolarVision AI Windows Installer
[Setup]
AppName=SolarVision AI – Professional Geospatial Intelligence Platform
AppVersion=1.0.0
DefaultDirName={autopf}\SolarVision AI
DefaultGroupName=SolarVision AI
OutputBaseFilename=SolarVisionAI-Setup-1.0.0
Compression=lzma2
SolidCompression=yes
LicenseFile=..\LICENSE
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Files]
Source: "..\dist\SolarVisionAI\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\SolarVision AI"; Filename: "{app}\SolarVisionAI.exe"
Name: "{autodesktop}\SolarVision AI"; Filename: "{app}\SolarVisionAI.exe"

[Run]
Filename: "{app}\SolarVisionAI.exe"; Description: "Launch SolarVision AI"; Flags: nowait postinstall skipifsilent
