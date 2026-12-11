// Loads a .sh3d file with Sweet Home 3D's own reader and prints what it contains.
// Run: java -Djava.awt.headless=true -Dstdout.encoding=UTF-8 -cp "$SH3D_LIB/*" tools/Sh3dCheck.java file.sh3d
import com.eteks.sweethome3d.io.HomeFileRecorder;
import com.eteks.sweethome3d.model.*;

public class Sh3dCheck {
  public static void main(String[] args) {
    try {
      Home home = new HomeFileRecorder(0, false, null, false, true).readHome(args[0]);
      int doors = 0, joined = 0;
      for (HomePieceOfFurniture p : home.getFurniture()) if (p instanceof HomeDoorOrWindow) doors++;
      for (Wall w : home.getWalls()) if (w.getWallAtStart() != null || w.getWallAtEnd() != null) joined++;
      System.out.println("walls=" + home.getWalls().size() + " rooms=" + home.getRooms().size()
          + " doors=" + doors + " joined=" + joined + " height=" + home.getWallHeight());
      for (Room r : home.getRooms())
        System.out.println("room " + r.getName() + " " + String.format(java.util.Locale.ROOT, "%.1f", r.getArea() / 10000));
    } catch (Exception e) {
      e.printStackTrace();
      System.exit(1);
    }
  }
}
