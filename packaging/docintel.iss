; Inno Setup recipe for the installer: iscc /DVersion=1.0.0 packaging\docintel.iss
#ifndef Version
  #error Pass the version with /DVersion=
#endif

[Setup]
AppId={{6B1C0A7E-4B0B-4C5B-9C0E-2F3D5D1E8A41}
AppName=DocIntel
AppVersion={#Version}
AppPublisher=Aeint Kyi Pyar Soe
AppPublisherURL=https://github.com/AeintKyiPyarSoe/DocIntel
DefaultDirName={autopf}\DocIntel
; Installs for the current user, so no administrator is needed
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
SetupIconFile=docintel.ico
UninstallDisplayIcon={app}\DocIntel.exe
SourceDir=.
OutputDir=..\dist
OutputBaseFilename=DocIntel-{#Version}-windows-x64-setup
Compression=lzma2
SolidCompression=yes
LZMANumBlockThreads=4
WizardStyle=modern

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"

[InstallDelete]
; An older version may hold files that this one no longer has
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\DocIntel\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\DocIntel"; Filename: "{app}\DocIntel.exe"
Name: "{autodesktop}\DocIntel"; Filename: "{app}\DocIntel.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\DocIntel.exe"; Description: "Start DocIntel (the first start downloads about 2.3 GB of models)"; Flags: postinstall nowait skipifsilent
